"""legato-check: correctness of a Legato release artifact on this GPU, by
Legato's own gate (legato_tools.criteria).

    legato-check --model Qwen/Qwen3-8B
    legato-check --model Qwen/Qwen3-8B --lengths 128 --batches 8

The cases: prompts of 128 and 1024 tokens x B 1 / 8 / 32, 1023 decode
steps each, on the store's check cells (B<b>_S<seq>_ordered: ordered
split-K, the same result for the same input; otherwise the shipped cells'
engine, cut and plan). Their reference data ships with the store
(<store>/<model>/reference/): the Hugging Face model's bf16 greedy tokens
and top-8 logits per step, and where one GPU holds it the fp32 model
teacher-forced on those tokens.

Per case: Legato's prefill of the reference's prompts (the first token
within tol of the reference's), then
  part 1, forced decoding: each step's input is the reference's token; the
    engine's own choice must be within tol of the fp32 top logit (the bf16
    reference's without an fp32 one), and its logits at the reference's
    top-8 ids are compared with the fp32 model's;
  part 2, free decoding: the engine's own tokens, valid ids; where they
    first differ from the reference's, the engine's token a near tie.
Per group (model, L, the batches run): part 1's choices off (and part 2's
divergences that are not near ties) at most the bf16 reference's own (at
least 1e-4 of the steps); the engine's error against fp32 (median, p99,
steps over tol) at most 1.25 x the bf16 reference's. Exit status 1 if a
case or a group fails; a JSON record to --json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

VERSION = "0.2"


def fail(msg, code=2):
    print(f"legato-check: error: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def reference_index(model, path, artifacts):
    from legato_rt import store
    d = path or os.path.join(store.root(artifacts), model.split("/")[-1], "reference")
    index = os.path.join(d, "index.json")
    if not os.path.isfile(index):
        fail(f"no reference data for {model} ({index}); legato-check runs the models whose "
             f"store has it")
    with open(index) as f:
        return d, json.load(f)


def run_case(model, length, batch, ref_dir, use_f32, checkpoint, artifacts, eos, softcap):
    import legato_rt
    import torch
    from legato_rt import store
    from .bench import load_runtime
    from .criteria import (bf16_stats, before_eos, first_check, forced_check, forced_f32_check,
                           free_check, load_case, load_f32)
    from .prompts import case_prompts
    ref = load_case(os.path.join(ref_dir, "bf16"), model, length, batch)
    f32 = load_f32(os.path.join(ref_dir, "f32"), model, length, batch) if use_f32 else None
    steps = ref["tokens"].shape[1] - 1
    try:
        path = store.find(model, batch, length + steps + 1, artifacts, ordered=True)
    except legato_rt.LoaderError as e:
        fail(e)
    rt, load_s = load_runtime(path, checkpoint, "legato-check", mode="forced")
    dec = rt.manifest["decode"]
    fp8 = any(s["role"] == "weight" and s["dtype"].startswith("float8")
              for s in rt.manifest["tensors"])
    if dec["batch"] != batch:
        fail(f"{path}: a batch of {dec['batch']}, the case's is {batch}")
    vocab = dec["vocab_size"]
    prompts = case_prompts(ref["rule"], model, length, batch, vocab, ref["topics"])
    result = {"model": model, "length": length, "batch": batch, "steps": steps,
              "cell": os.path.basename(path), "reference": "fp32" if f32 is not None else "bf16",
              "fp8": fp8,
              "load_s": round(load_s, 1), "problems": []}

    # The first decode inputs are the reference's first tokens (both parts
    # follow the reference from there); the prefill's own are checked.
    ref_first = torch.from_numpy(ref["tokens"][:, 0].copy()).int()
    positions = [len(p) for p in prompts]

    def start():
        first = rt.prefill(prompts)
        rt.reset(ref_first, positions, kv=None)
        return first

    first = start()
    problems, near = first_check(first.numpy(), ref, f32, "legato")
    result["problems"] += problems
    result["first_near_ties"] = near

    t0 = time.time()
    tokens = ref["tokens"][:, 1:steps + 1].T.copy()
    out = rt.decode_forced(tokens, ref["ids"][:, 1:steps + 1].transpose(1, 0, 2).copy())
    result["forced_s"] = round(time.time() - t0, 1)
    if not np.array_equal(out["tokens"].cpu().numpy(), tokens):
        result["problems"].append("forced run: the logged inputs are not the reference tokens")
    chosen, logits = out["chosen"].cpu().numpy(), out["logits"].cpu().numpy()
    if softcap:
        # The final soft-cap (Gemma-2), left out of the graph (the argmax is
        # unchanged), as the references' logits have it.
        logits = (np.tanh(logits.astype(np.float64) / softcap) * softcap).astype(logits.dtype)
    judged = before_eos(ref["tokens"], eos, steps)
    if f32 is None:
        s = bf16_stats(chosen, logits, ref, judged)
        result.update(choice_failures=len(s["choice_failures"]), ref_choice_failures=0,
                      choice_steps=s["choice_steps"],
                      first_choice_failures=s["choice_failures"][:10],
                      engine_vs_bf16=s["engine_vs_bf16"], errors=s["errors"])
    else:
        f = forced_f32_check(chosen, logits, ref, f32, judged)
        result.update(choice_failures=len(f["choice_failures"]),
                      ref_choice_failures=f["ref_choice_failures"],
                      choice_steps=f["choice_steps"],
                      first_choice_failures=f["choice_failures"][:10],
                      engine_vs_f32=f["engine"], hf_vs_f32=f["hf"], errors=f["errors"])
    bad, worst, near = forced_check(chosen, logits, ref)
    result.update(bf16_tol_failures=len(bad), bf16_largest_error=round(worst, 4),
                  near_tie_choices=near)

    rt.set_mode("normal")
    start()
    t0 = time.time()
    free = rt.decode(steps).cpu().numpy()
    result["free_s"] = round(time.time() - t0, 1)
    off = []
    problems, firsts = free_check(free, ref, vocab, f32, off)
    result["problems"] += problems
    diverged = [f for f in firsts if f >= 0]
    result.update(free_choice_failures=len(off), first_free_choice_failures=off[:10],
                  free_diverged=len(diverged), free_first_divergence=min(diverged, default=-1),
                  free_median_divergence=int(np.median(diverged)) if diverged else -1)
    rt.close()
    del rt
    return result


def case_line(r):
    if r["reference"] == "bf16":
        e = r["engine_vs_bf16"]
        part1 = (f"forced against bf16: choices off {r['choice_failures']}, error median "
                 f"{e['median']:.3f}, p99 {e['p99']:.2f}, over tol {e['over']} of {e['steps']}")
    else:
        e, h = r["engine_vs_f32"], r["hf_vs_f32"]
        part1 = (f"forced against fp32: choices off {r['choice_failures']} (bf16 ref "
                 f"{r['ref_choice_failures']}), error median {e['median']:.3f} (bf16 ref "
                 f"{h['median']:.3f}), p99 {e['p99']:.2f} ({h['p99']:.2f}), over tol "
                 f"{e['over']} ({h['over']}) of {e['steps']}")
    return (f"{r['model'].split('/')[-1]} L={r['length']} B={r['batch']}: "
            f"{'PASS' if not r['problems'] else 'FAIL'}; {part1}; free: {r['free_diverged']} of "
            f"{r['batch']} diverge, first at {r['free_first_divergence']}, not a near tie "
            f"{r['free_choice_failures']}; first-token near ties {r['first_near_ties']}; "
            f"{r['forced_s']} / {r['free_s']} s")


def group_check(model, length, batches, members, choices, bf16_only, fp8=False):
    """Part 1 over the group (model, L): the choices off (forced and free),
    the error distribution. Returns the group's record."""
    from .criteria import (bf16_group_check, bf16_limits, choice_check,
                           distribution_check)
    forced_off, free_off, ref_off, steps = (sum(x) for x in zip(*choices))
    off = forced_off + free_off
    allowed, problems = choice_check(off, ref_off, steps)
    group = {"model": model, "length": length, "batches": batches, "choice_failures": off,
             "forced_choice_failures": forced_off, "free_choice_failures": free_off,
             "ref_choice_failures": ref_off, "choices_allowed": allowed, "choice_steps": steps}
    part11 = (f"choices off {off} (forced {forced_off} + free {free_off}; <= {allowed}; {steps} "
              f"steps before EOS)")
    flat = [np.concatenate(x) for x in zip(*members)]
    if bf16_only:
        lim = bf16_limits(fp8)
        e, more = bf16_group_check(*flat, limits=lim)
        group.update(engine_vs_bf16=e)
        group.update(limits=lim)
        text = (f"error against bf16 ({lim['name']} limits): median {e['median']:.3f} (<= "
                f"{lim['median']:.3f}), p99 {e['p99']:.2f} (<= {lim['p99']:.2f}), over tol "
                f"{e['over']} of {e['steps']} (<= {lim['over'] * e['steps']:.0f})")
    else:
        e, h, more = distribution_check(*flat)
        group.update(engine_vs_f32=e, hf_vs_f32=h)
        text = (f"error against fp32, engine (bf16 ref): median {e['median']:.3f} "
                f"({h['median']:.3f}), p99 {e['p99']:.2f} ({h['p99']:.2f}), over tol {e['over']} "
                f"({h['over']}) of {e['steps']}")
    group["problems"] = problems + more
    group["line"] = (f"{model.split('/')[-1]} L={length} group (B = "
                     f"{', '.join(map(str, batches))}): "
                     f"{'PASS' if not group['problems'] else 'FAIL'}; {part11}; {text}")
    return group


def main(argv=None):
    ap = argparse.ArgumentParser(prog="legato-check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the model's Hugging Face id")
    ap.add_argument("--lengths", nargs="+", type=int, default=None,
                    help="prompt lengths (default: every one the reference data has)")
    ap.add_argument("--batches", nargs="+", type=int, default=None,
                    help="batches (default: every one the reference data has)")
    ap.add_argument("--checkpoint", default=None,
                    help="the checkpoint: a directory, or a model id in the local Hugging Face "
                         "cache (default: --model)")
    ap.add_argument("--artifacts", default=None, help="the artifact store ($LEGATO_ARTIFACTS)")
    ap.add_argument("--reference", default=None,
                    help="the reference data (default: <store>/<model>/reference)")
    ap.add_argument("--bf16-only", action="store_true",
                    help="judge against the bf16 reference alone even where an fp32 one ships "
                         "(as for the models without one; calibration of the bf16-only limits)")
    ap.add_argument("--json", default=None, help="also write the record to this file")
    args = ap.parse_args(argv)

    import legato_rt
    import torch
    from .criteria import eos_ids
    ref_dir, index = reference_index(args.model, args.reference, args.artifacts)
    model = index["model"]
    if model.split("/")[-1] != args.model.split("/")[-1]:
        fail(f"{ref_dir} holds {model}'s reference data, not {args.model}'s")
    cases = sorted((c["length"], c["batch"], c) for c in index["cases"].values())
    cases = [(l, b, c) for l, b, c in cases
             if (args.lengths is None or l in args.lengths)
             and (args.batches is None or b in args.batches)]
    if not cases:
        fail("no reference case for these lengths and batches; the reference data has "
             + ", ".join(f"L {c['length']} B {c['batch']}" for c in index["cases"].values()))
    bf16_only = args.bf16_only or any(c["f32"] is None for _, _, c in cases)
    torch.cuda.init()
    device = legato_rt.device_report()
    print(f"legato-check: {device['gpu']} ({device['arch']}, {device['sms']} SMs), driver "
          f"{device['driver']}; {model}, {len(cases)} cases against the "
          f"{'bf16' if bf16_only else 'fp32'} reference", flush=True)
    checkpoint = args.checkpoint or model
    eos = eos_ids(checkpoint)
    results, groups = [], []
    for length in sorted({l for l, _, _ in cases}):
        members, choices, batches = [], [], []
        for batch in [b for l, b, _ in cases if l == length]:
            r = run_case(model, length, batch, ref_dir, not bf16_only, checkpoint,
                         args.artifacts, eos, index.get("final_softcap"))
            members.append(r.pop("errors"))
            choices.append((r["choice_failures"], r["free_choice_failures"],
                            r["ref_choice_failures"], r["choice_steps"]))
            batches.append(batch)
            results.append(r)
            print(case_line(r), flush=True)
            for p in r["problems"]:
                print(f"    {p}", flush=True)
        g = group_check(model, length, batches, members, choices, bf16_only,
                        any(r["fp8"] for r in results if r["length"] == length))
        groups.append(g)
        print(g.pop("line"), flush=True)
        for p in g["problems"]:
            print(f"    {p}", flush=True)
    failed = [r for r in results if r["problems"]]
    failed_groups = [g for g in groups if g["problems"]]
    passed = not failed and not failed_groups
    record = {"tool": f"legato-check {VERSION}", "model": model, "pass": passed,
              "reference": "bf16" if bf16_only else "fp32", "cases": results, "groups": groups,
              "device": device}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(record, f, indent=1)
    print(f"legato-check: {model.split('/')[-1]}: {'PASS' if passed else 'FAIL'}; "
          f"{len(results) - len(failed)} of {len(results)} cases pass (first token, free "
          f"decoding), {len(groups) - len(failed_groups)} of {len(groups)} groups pass (choices, "
          f"error distribution)", flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

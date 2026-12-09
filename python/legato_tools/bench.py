"""legato-bench: time per decode step (the paper's metric) of an Legato
release artifact on this GPU.

    legato-bench --list
    legato-bench --model Qwen/Qwen3-8B --batch 32 --length 1024 --output 128

The run takes the smallest artifact that holds it (the smallest batch
bucket at least --batch, its slots above --batch empty; the smallest
context class at least --length + --output), makes the weights from the
model's Hugging Face checkpoint in the local cache (download it first:
`hf download <model>`), prefills --batch prompts of --length tokens and
decodes --output - 1 steps after each prompt's first token.

Prompts (--prompts): "words" (the paper's, prompts.word_prompts: request r
a seeded sequence of word tokens whose text encodes back to the same ids;
the model's tokenizer from the local cache; the baselines read the same
prompts) or "random" (seeded random ids, no tokenizer).

Reported, as the paper's tables (docs: ms per decode step):
  launch    the best of --repeats launches of --output - 1 steps, ms /
            steps, from the launch call to the synchronized end (launch and
            host costs included; the prefill before each launch is not);
            the paper's Legato number;
  marginal  (that launch - the best launch of 1 step) / (--output - 2)
            (launch and host costs cancel);
  tokens    every request's first token and every launch's tokens valid ids
            (empty slots -1); a launch more than 20 % faster than the
            median of the launches is reported too (a run that went wrong
            without an invalid id gets cheaper);
  device    GPU, driver, CUDA, torch and FlashInfer versions.
A JSON record goes to stdout (and to --json).
"""

import argparse
import json
import os
import sys
import time

VERSION = "0.2"


def fail(msg, code=2):
    print(f"legato-bench: error: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def load_runtime(path, checkpoint, tool, mode="normal"):
    """legato_rt.load with the checkpoint; exits with a hint if the
    checkpoint is not in the local cache. Returns (Runtime, seconds)."""
    import legato_rt
    start = time.perf_counter()
    try:
        rt = legato_rt.load(path, checkpoint=checkpoint, mode=mode)
    except legato_rt.LoaderError as e:
        fail(e)
    except Exception as e:
        if isinstance(e, FileNotFoundError) or "LocalEntryNotFound" in type(e).__name__:
            print(f"{tool}: error: the checkpoint of {checkpoint} is not in the local Hugging "
                  f"Face cache: download it first (hf download {checkpoint}; gated models need "
                  f"hf auth login and the licence accepted on huggingface.co) ({e})",
                  file=sys.stderr, flush=True)
            sys.exit(2)
        raise
    return rt, time.perf_counter() - start


def device_line(device):
    return (f"{device['gpu']} ({device['arch']}, {device['sms']} SMs, {device['memory_gib']} "
            f"GiB), driver {device['driver']} (CUDA {device['driver_cuda']})")


def bench_prompts(kind, model, length, batch, vocab, seed):
    """`batch` prompts of `length` token ids."""
    import torch
    if kind == "words":
        from .prompts import tokenizer, word_prompts
        return word_prompts(length, batch, tokenizer(model))
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (length,), generator=gen).tolist() for _ in range(batch)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="legato-bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="the model's Hugging Face id, e.g. Qwen/Qwen3-8B")
    ap.add_argument("--batch", type=int, help="requests decoded together")
    ap.add_argument("--length", type=int, help="prompt tokens a request")
    ap.add_argument("--output", type=int, default=128,
                    help="tokens generated a request, the prefill's first one included (>= 3)")
    ap.add_argument("--prompts", choices=("words", "random"), default="words",
                    help="the paper's word prompts (default) or seeded random ids")
    ap.add_argument("--checkpoint", default=None,
                    help="the checkpoint: a directory, or a model id in the local Hugging Face "
                         "cache (default: --model)")
    ap.add_argument("--repeats", type=int, default=3, help="timed launches; the best counts")
    ap.add_argument("--seed", type=int, default=0, help="--prompts random: the seed")
    ap.add_argument("--artifacts", default=None, help="the artifact store ($LEGATO_ARTIFACTS)")
    ap.add_argument("--json", default=None, help="also write the record to this file")
    ap.add_argument("--list", action="store_true", help="list the models and artifacts and stop")
    args = ap.parse_args(argv)

    import legato_rt
    from legato_rt import store

    if args.list:
        try:
            for m in store.models(args.artifacts):
                cells = ", ".join(f"B{b} S{s}" for b, s in store.cells(m, args.artifacts))
                check = store.cells(m, args.artifacts, ordered=True)
                print(f"{m}: {cells}" + (f"; legato-check: {len(check)} cells" if check else ""))
        except legato_rt.LoaderError as e:
            fail(e)
        return
    if not (args.model and args.batch and args.length):
        fail("--model, --batch and --length are needed (or --list)")
    if args.batch < 1 or args.length < 1 or args.output < 3 or args.repeats < 1:
        fail("--batch and --length at least 1, --output at least 3, --repeats at least 1")

    import numpy as np
    import torch
    try:
        path = store.find(args.model, args.batch, args.length + args.output, args.artifacts)
        art = legato_rt.Artifact(path)
    except legato_rt.LoaderError as e:
        fail(e)
    dec = art.manifest["decode"]
    if dec["model"].split("/")[-1] != args.model.split("/")[-1]:
        fail(f"{path} holds {dec['model']}, not {args.model}")
    checkpoint = args.checkpoint or dec["model"]
    torch.cuda.init()
    device = legato_rt.device_report()
    print(f"legato-bench: {device_line(device)}; artifact {os.path.basename(path)}", flush=True)

    rt, load_s = load_runtime(art, checkpoint, "legato-bench")
    vocab, slots = dec["vocab_size"], dec["batch"]
    prompts = bench_prompts(args.prompts, dec["model"], args.length, args.batch, vocab, args.seed)
    prompts = prompts + [None] * (slots - args.batch)
    live = torch.tensor([p is not None for p in prompts])
    steps = args.output - 1

    def launch(n):
        """(ms, tokens [n, slots] CPU) of one launch of n steps after a prefill."""
        first = rt.prefill(prompts)
        torch.cuda.synchronize()
        t = time.perf_counter()
        log = rt.decode(n)
        ms = (time.perf_counter() - t) * 1000
        return ms, first, log.cpu()

    def valid(log):
        return bool(((log >= 0) & (log < vocab))[:, live].all() and (log[:, ~live] == -1).all())

    _, first, _ = launch(min(steps, 10))                    # warm-up
    first_ok = int(((first >= 0) & (first < vocab))[live].sum())
    one = min(launch(1)[0] for _ in range(args.repeats))
    runs = [launch(steps) for _ in range(args.repeats)]
    problems = []
    if first_ok != args.batch:
        problems.append(f"first tokens: {args.batch - first_ok} not valid ids")
    invalid = [i for i, (_, _, log) in enumerate(runs) if not valid(log)]
    if invalid:
        problems.append(f"invalid token ids (launch {', '.join(map(str, invalid))} of {len(runs)})")
    ms = [m for m, _, _ in runs]
    good = [m for i, m in enumerate(ms) if i not in invalid] or ms
    best, median = min(good), float(np.median(ms))
    fast = [i for i, m in enumerate(ms) if m < 0.8 * median]
    if fast:
        problems.append(f"launch {', '.join(map(str, fast))} more than 20 % faster than the "
                        f"median ({min(ms) / steps:.3f} against {median / steps:.3f} ms per step)")
    launch_ms, marginal_ms = best / steps, (best - one) / (steps - 1)
    distinct = len({tuple(runs[0][2][:, r].tolist()) for r in range(args.batch)})

    record = {"tool": f"legato-bench {VERSION}", "engine": "legato", "model": dec["model"],
              "batch": args.batch, "length": args.length, "output": args.output,
              "prompts": args.prompts, "seed": args.seed if args.prompts == "random" else None,
              "repeats": args.repeats, "ms_per_step": round(launch_ms, 3),
              "launch_ms": round(launch_ms, 4), "marginal_ms": round(marginal_ms, 4),
              "launches_ms": [round(m / steps, 4) for m in ms],
              "artifact": {"cell": os.path.basename(path), "batch": slots,
                           "max_seq_len": dec["max_seq_len"],
                           "engine_sha256": art.manifest["engine"]["sha256"]},
              "tokens": {"valid": not problems, "distinct_requests": distinct},
              "problems": problems, "load_s": round(load_s, 1),
              "weights_s": round(rt.weight_seconds, 1), "device": device}
    text = json.dumps(record, indent=1)
    print(text, flush=True)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(f"legato-bench: {dec['model'].split('/')[-1]} B{args.batch} L{args.length} "
          f"O{args.output} ({args.prompts} prompts, artifact {os.path.basename(path)}): launch "
          f"{launch_ms:.3f}, marginal {marginal_ms:.3f} ms/step; tokens "
          f"{'valid' if not problems else 'PROBLEMS: ' + '; '.join(problems)}; load "
          f"{load_s:.1f} s; {device['gpu']}, driver {device['driver']}", flush=True)
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()

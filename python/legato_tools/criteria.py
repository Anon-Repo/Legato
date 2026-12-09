"""The correctness criteria of legato-check (the authors' internal gate
uses this same module).

The reference data: a bf16 reference (the Hugging Face model's greedy
tokens and top-8 logits per step, load_case) and its fp32 counterpart
(the model in fp32 teacher-forced on those tokens, load_f32). Part 1: a
forced run (the reference's tokens as inputs) judged by its choices
(within tol of the fp32 top logit) and its logit errors against fp32,
relative to the bf16 reference's own; part 2: a free run, valid ids, its
first divergence a near tie.
"""

import json
import math
from pathlib import Path

import numpy as np

from .prompts import BENCH_RULE, model_tag

TOLERANCE_ABS = 0.3
TOLERANCE_ULPS = 10


def bf16_ulp(values):
    """Spacing of bf16 numbers at `values` (8 significant bits)."""
    magnitude = np.maximum(np.abs(values), np.finfo(np.float32).tiny)
    return np.exp2(np.floor(np.log2(magnitude)) - 7)


def tolerance(top1):
    """The gate's near-tie tolerance at a top logit `top1`."""
    return np.maximum(TOLERANCE_ABS, TOLERANCE_ULPS * bf16_ulp(top1))


LENGTHS = (128, 1024)
BATCHES = (1, 8, 32)
MARGIN = 1.25      # part 1.2: the engine's errors against fp32 relative to the bf16 model's
FLOOR = 0.001      # part 1.2: steps over tol always allowed, as a fraction of all steps
CHOICE_FLOOR = 1e-4   # part 1.1: choices off always allowed, as a fraction of all steps (R2)


def load_case(ref_dir, model, length, batch):
    """A reference case; "rule" / "topics": the prompt rule it was made with
    and its requests' topics (R1, M1: prompts.case_prompts gives its
    prompts; topics None: R1's default)."""
    data = np.load(Path(ref_dir) / f"{model_tag(model)}_in{length}_b{batch}.npz")
    meta = json.loads(str(data["meta"]))
    return {"tokens": data["tokens"], "ids": data["topk_ids"], "logits": data["topk_logits"],
            "rule": meta.get("prompt_rule", BENCH_RULE), "topics": meta.get("topics")}


def load_f32(f32_dir, model, length, batch):
    """An fp32 reference case: "at" [B, T, 8] (at the bf16
    reference's top-8 ids), "ids" / "logits" [B, T, 8] (its own top-8)."""
    data = np.load(Path(f32_dir) / f"{model_tag(model)}_in{length}_b{batch}.npz")
    return {"at": data["at_ref_ids"], "ids": data["topk_ids"], "logits": data["topk_logits"],
            "topics": json.loads(str(data["meta"])).get("topics")}


def _steps(a, steps, first=1):
    """[B, T, ...] -> the forced run's steps [S, B, ...] (step j: index j +
    first)."""
    return np.swapaxes(a[:, first:first + steps], 0, 1)


def f32_near_tie(tokens, ref, f32, first=1):
    """tokens [S, B] (step j: the reference's index j + first): whether each
    is within tol of the fp32 top logit, its fp32 logit taken from the fp32
    top-8 or the fp32 logits at the bf16 reference's top-8 (not found in
    either: not a near-tie)."""
    steps = tokens.shape[0]
    s = lambda a: _steps(a, steps, first)
    ids = np.concatenate([s(f32["ids"]), s(ref["ids"])], -1)
    values = np.concatenate([s(f32["logits"]), s(f32["at"])], -1)
    top = s(f32["logits"])[..., 0]
    match = ids == tokens[..., None]
    value = np.where(match, values, -np.inf).max(-1)
    return match.any(-1) & (value >= top - tolerance(top))


def distribution(e, tol):
    return {"median": float(np.median(e)), "p99": float(np.percentile(e, 99)),
            "max": float(e.max()), "over": int((e > tol).sum()), "steps": int(e.size)}


def distribution_check(engine, hf, tol):
    """Part 1.2 on errors against fp32 (flat arrays, with each step's tol):
    the engine's median and p99 at most MARGIN x the bf16 reference's, its
    steps over tol at most MARGIN x the bf16 reference's (at least FLOOR of
    all steps). Returns (engine stats, bf16 reference stats, problems)."""
    e, h = distribution(engine, tol), distribution(hf, tol)
    problems = []
    for key in ("median", "p99"):
        if e[key] > MARGIN * h[key]:
            problems.append(f"error {key} against fp32 {e[key]:.3f} > {MARGIN} x the bf16 "
                            f"reference's {h[key]:.3f}")
    allowed = max(MARGIN * h["over"], FLOOR * engine.size)
    if e["over"] > allowed:
        problems.append(f"{e['over']} steps over tol against fp32 > {allowed:.0f} (the bf16 "
                        f"reference: {h['over']})")
    return e, h, problems


def choice_check(off, ref_off, steps):
    """Part 1.1 over a group: `off` choices not within tol of `steps`, at
    most the bf16 reference's own `ref_off`, at least CHOICE_FLOOR of the
    steps. Returns (allowed, problems)."""
    allowed = max(ref_off, math.ceil(CHOICE_FLOOR * steps))
    problems = ([f"{off} choices not within tol > {allowed} (the bf16 reference: {ref_off}; "
                 f"{CHOICE_FLOOR:g} of {steps} steps)"] if off > allowed else [])
    return allowed, problems


# M3 (the user, 2026-11-03): the tokens that end an instruction model's turn
# end its answer too (Gemma-2 answers, writes <end_of_turn>, then loops on
# it): judged and checked for repeats only before them, as before an EOS.
TURN_ENDS = ("<end_of_turn>",)


def eos_ids(model):
    """The model's end-of-sequence token ids (its generation config, else
    its tokenizer's), and its tokenizer's turn-end tokens (TURN_ENDS)."""
    from transformers import GenerationConfig
    from .prompts import tokenizer
    try:
        eos = GenerationConfig.from_pretrained(model, local_files_only=True).eos_token_id
    except OSError:                                 # no generation_config.json
        eos = None
    tok = tokenizer(model)
    if eos is None:
        eos = tok.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    vocab = tok.get_vocab()
    ids |= {vocab[t] for t in TURN_ENDS if t in vocab}
    return ids


def before_eos(tokens, eos, steps):
    """[S, B]: step j's inputs (the reference's tokens 0 .. j of the request,
    tokens [B, T]) hold no end-of-sequence token (eos: a set of ids; None:
    every step)."""
    if not eos:
        return np.ones((steps, tokens.shape[0]), bool)
    seen = np.cumsum(np.isin(tokens[:, :steps], list(eos)), axis=1) > 0      # [B, S]
    return ~seen.T


def forced_f32_check(chosen, logits, ref, f32, judged=None):
    """Part 1 of one case against the fp32 reference. chosen [S, B], logits
    [S, B, 8]; judged [S, B]: the steps part 1.1 judges (M1: before the
    request's first end-of-sequence token; None: all). Returns
    {"choice_failures": [(step, request)] (1.1), "ref_choice_failures": the
    bf16 reference's own tokens not within tol (count), "choice_steps": the
    steps judged, "engine" / "hf": this case's error statistics
    (information), "errors": (engine, bf16 reference, tol) flat, for 1.2 over
    the case's group (every step)}."""
    steps = chosen.shape[0]
    judged = np.ones(chosen.shape, bool) if judged is None else judged
    ok = f32_near_tie(chosen, ref, f32) | ~judged
    ref_ok = f32_near_tie(_steps(ref["tokens"], steps), ref, f32) | ~judged
    exact = _steps(f32["at"], steps)
    tol = tolerance(_steps(f32["logits"], steps)[..., 0]).ravel()
    engine = np.abs(logits - exact).max(-1).ravel()
    hf = np.abs(_steps(ref["logits"], steps) - exact).max(-1).ravel()
    return {"choice_failures": [(int(j), int(r)) for j, r in zip(*np.nonzero(~ok))],
            "ref_choice_failures": int((~ref_ok).sum()), "choice_steps": int(judged.sum()),
            "engine": distribution(engine, tol), "hf": distribution(hf, tol),
            "errors": (engine, hf, tol)}


def forced_check(chosen, logits, ref):
    """The first definition (information only): a fixed tol against the bf16
    reference at every step. chosen [S, B], logits [S, B, 8] of a forced run
    (step j: the reference's token j + 1). Returns (failing (step, request)
    pairs, largest logit error, near-tie choices)."""
    steps = chosen.shape[0]
    ids = ref["ids"][:, 1:steps + 1].transpose(1, 0, 2)          # [S, B, 8]
    want = ref["logits"][:, 1:steps + 1].transpose(1, 0, 2)
    tol = tolerance(want[..., 0])                                  # [S, B]
    err = np.abs(logits - want).max(-1)
    match = ids == chosen[..., None]
    found = match.any(-1)
    picked = np.where(match, want, -np.inf).max(-1)
    ok = found & (picked >= want[..., 0] - tol) & (err <= tol)
    near = int((ok & (chosen != ids[..., 0])).sum())
    bad = [(int(j), int(r)) for j, r in zip(*np.nonzero(~ok))]
    return bad, float(err.max()), near


# --bf16-only, part 1.2 per group (P6b): the largest of Qwen3-4B / 8B / 14B
# and Llama-3.1-8B (whose fp32 gate passes) x MARGIN: steps over tol 816 of
# 32736 (Qwen3-4B L1024 B32), error median 0.25, p99 4.50.
BF16_OVER = MARGIN * 816 / 32736
BF16_MEDIAN = MARGIN * 0.25
BF16_P99 = MARGIN * 4.50
BF16_LIMITS = {"name": "bf16", "over": BF16_OVER, "median": BF16_MEDIAN, "p99": BF16_P99}
# The FP8 (W8A8, block-128) models against their bf16 W8A8 reference
# (2026-12-09): each limit the larger of BF16's and
# MARGIN x the largest of the FP8 models whose fp32 check passes (Qwen3-8B-FP8
# and 14B-FP8, legato-check --bf16-only, results/h100/fp8_calib:
# median 0.500 in all four groups, p99 1.50, over tol 176 of 41943). Only the
# median rises (0.3125 -> 0.625): every FP8 model's is 0.500, two bf16 ulps,
# from the FP8 MMA's accumulation (about 14 bits); p99 and steps over tol stay
# BF16's (the FP8 models' far below them; the BF16 calibration saw them vary
# by model up to 2.5 %).
FP8_LIMITS = {"name": "fp8", "over": max(BF16_OVER, MARGIN * 176 / 41943),
              "median": max(BF16_MEDIAN, MARGIN * 0.500), "p99": max(BF16_P99, MARGIN * 1.50)}


def bf16_limits(fp8):
    """The --bf16-only limits of a model: FP8_LIMITS for an FP8 one, else
    BF16_LIMITS."""
    return FP8_LIMITS if fp8 else BF16_LIMITS


def bf16_stats(chosen, logits, ref, judged=None):
    """Part 1 against the bf16 reference alone (--bf16-only, P6: no fp32
    reference fits one GPU for Qwen3-32B). chosen [S, B], logits [S, B, 8];
    judged [S, B]: the steps part 1.1 judges (as forced_f32_check).
    {"choice_failures": [(step, request)] whose choice is not within tol of
    the bf16 top logit (by its top-8; 1.1 per group: at most CHOICE_FLOOR
    of the steps, the reference's own being 0 by definition), "choice_steps",
    "engine_vs_bf16": the distribution of max |logit - bf16| at the top-8
    ids, tol per step, "errors": (errors, tols) flat, for bf16_group_check}."""
    steps = chosen.shape[0]
    judged = np.ones(chosen.shape, bool) if judged is None else judged
    ids, want = _steps(ref["ids"], steps), _steps(ref["logits"], steps)
    tol = tolerance(want[..., 0])
    match = ids == chosen[..., None]
    picked = np.where(match, want, -np.inf).max(-1)
    ok = (match.any(-1) & (picked >= want[..., 0] - tol)) | ~judged
    err = np.abs(logits - want).max(-1)
    return {"choice_failures": [(int(j), int(r)) for j, r in zip(*np.nonzero(~ok))],
            "choice_steps": int(judged.sum()),
            "engine_vs_bf16": distribution(err.ravel(), tol.ravel()),
            "errors": (err.ravel(), tol.ravel())}


def bf16_group_check(errors, tols, limits=None):
    """--bf16-only part 1.2 over a group (model, L): the engine's errors
    against the bf16 reference within the calibrated limits (default
    BF16_LIMITS; bf16_limits). Returns (statistics, problems)."""
    lim = limits or BF16_LIMITS
    e = distribution(errors, tols)
    problems = []
    if e["over"] > lim["over"] * e["steps"]:
        problems.append(f"{e['over']} of {e['steps']} steps over tol against the bf16 reference "
                        f"> {lim['over']:.4f} of them ({lim['name']} limits)")
    if e["median"] > lim["median"]:
        problems.append(f"error median {e['median']:.3f} > {lim['median']:.3f} "
                        f"({lim['name']} limits)")
    if e["p99"] > lim["p99"]:
        problems.append(f"error p99 {e['p99']:.2f} > {lim['p99']:.2f} ({lim['name']} limits)")
    return e, problems


def free_check(tokens, ref, vocab, f32=None, off=None):
    """tokens [S, B] of a free run. Returns (problems, first divergence per
    request (-1: none)). The token at the first divergence must be a
    near-tie of the fp32 reference (f32), or without it of the bf16
    reference. off (a list): such a divergence that is not a near-tie is
    appended to it as (step, request), a choice off for part 1.1's group
    count (the gate, M3), instead of a problem."""
    steps, batch = tokens.shape
    want = ref["tokens"][:, 1:steps + 1].T                          # [S, B]
    problems = []
    if ((tokens < 0) | (tokens >= vocab)).any():
        problems.append("invalid token ids")
    near = f32_near_tie(tokens, ref, f32) if f32 is not None else None
    first = []
    for r in range(batch):
        differ = np.flatnonzero(tokens[:, r] != want[:, r])
        if not differ.size:
            first.append(-1)
            continue
        j = int(differ[0])
        first.append(j + 1)                       # the reference's step index
        ids = ref["ids"][r, j + 1].tolist()
        logits = ref["logits"][r, j + 1]
        t = tokens[j, r]
        if near is not None:
            ok = bool(near[j, r])
        else:
            ok = t in ids and logits[ids.index(t)] >= logits[0] - tolerance(logits[0])
        if not ok and off is not None:
            off.append((j + 1, r))
        elif not ok:
            problems.append(f"request {r}: token {t} at step {j + 1} is not a near-tie "
                            f"(reference top-8 {ids})")
    return problems, first


def first_check(first, ref, f32, prefill):
    """The prefill's first tokens [B] against the reference's (index 0).
    hf: equal (the reference's own prefill). Otherwise (the engine's): equal or within tol of
    the fp32 top logit (f32; without it of the bf16 reference's), as a decode
    choice. Returns (problems, near-tie count)."""
    first = np.asarray(first)
    want = ref["tokens"][:, 0]
    differ = first != want
    if prefill == "hf" or not differ.any():
        return (["the prefill's first token differs from the reference's"]
                if differ.any() else []), 0
    if f32 is not None:
        ok = f32_near_tie(first[None], ref, f32, first=0)[0]
    else:
        ok = np.array([t in ids and v[list(ids).index(t)] >= v[0] - tolerance(v[0])
                       for t, ids, v in zip(first, ref["ids"][:, 0], ref["logits"][:, 0])])
    bad = differ & ~ok
    problems = [f"the prefill's first token is not a near-tie for {int(bad.sum())} requests"
                ] if bad.any() else []
    return problems, int((differ & ok).sum())

"""legato-baseline: decode step time of SGLang, vLLM or TensorRT-LLM on the
paper's prompts and by the paper's method, for comparison with legato-bench.
Runs in the engine's own environment (its container or virtual
environment: release/baselines/run.sh), with legato_tools on PYTHONPATH:

    python -m legato_tools.baseline --engine sglang --model Qwen/Qwen3-8B \
        --batch 32 --length 1024 --output 128 --out results/

The prompts: prompts.word_prompts (as legato-bench's: request r a seeded
sequence of word tokens whose text encodes back to the same ids), from the
model's tokenizer in the local Hugging Face cache.

  sglang    its one-batch benchmark (python -m sglang.benchmark.one_batch,
            --prompt-filename: a line of text per request), a warm-up
            process, then a measured one; mean step = (total - prefill) /
            (O - 1); its median decode step too;
  vllm,     legato_tools.llm_step: a static batch of B requests (the ids),
  trtllm    each prefilled whole, O tokens greedy with the EOS ignored, CUDA
            graphs on; a warm-up generate, then the best of repeats; mean
            step = (O-run - base-run) / (O - base) (base 32 tokens, at most
            O / 4).
The paper's tables give the mean step. A JSON record goes to stdout and to
--out/<engine>_<model>_in<L>_out<O>_b<B>.json.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

VERSION = "0.1"
ENGINES = ("sglang", "vllm", "trtllm")


def fail(msg, code=2):
    print(f"legato-baseline: error: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def device():
    try:
        import torch
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "sms": p.multi_processor_count, "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda}
    except Exception as e:                       # the record without it
        return {"error": str(e)}


def run(cmd, log, timeout):
    with open(log, "w", encoding="utf-8") as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def sglang(args, prompts, tok, stem):
    from .prompts import word_text
    import sglang as sg
    text = os.path.join(args.out, f"{stem}_prompts.txt")
    with open(text, "w", encoding="utf-8") as f:
        f.write("\n".join(word_text(ids, tok) for ids in prompts) + "\n")
    for phase in ("warmup", "measure"):
        result = os.path.join(args.out, f"{stem}_{phase}.jsonl")
        if os.path.exists(result):
            os.remove(result)
        cmd = [sys.executable, "-m", "sglang.benchmark.one_batch", "--model-path", args.model,
               "--tp-size", "1", "--dtype", "bfloat16", "--batch-size", str(args.batch),
               "--input-len", str(args.length), "--output-len", str(args.output),
               "--run-name", f"{stem}_{phase}", "--result-filename", result,
               "--prompt-filename", text]
        if args.mem is not None:
            cmd += ["--mem-fraction-static", str(args.mem)]
        if args.trust_remote_code:
            cmd += ["--trust-remote-code"]
        code = run(cmd, result.replace(".jsonl", ".log"), args.timeout)
        if code or not os.path.isfile(result):
            fail(f"sglang {phase}: exit {code} (see {result.replace('.jsonl', '.log')})", 1)
    with open(result, encoding="utf-8") as f:
        record = json.loads([x for x in f.read().splitlines() if x.strip()][-1])
    prefill, total = record["prefill_latency"], record["total_latency"]
    return {"version": f"sglang {sg.__version__}", "prefill_ms": 1000 * prefill,
            "mean_ms": 1000 * (total - prefill) / (args.output - 1),
            "median_ms": 1000 * record["median_decode_latency"]}


def llm_step(args, prompts, stem):
    ids = os.path.join(args.out, f"{stem}_ids.json")
    result = os.path.join(args.out, f"{stem}_llm_step.json")
    plan = os.path.join(args.out, f"{stem}_plan.json")
    with open(ids, "w") as f:
        json.dump(prompts, f)
    with open(plan, "w") as f:
        json.dump([{"ids": ids, "output": args.output, "result": result}], f)
    cmd = [sys.executable, "-m", "legato_tools.llm_step", "--engine", args.engine,
           "--model", args.model, "--plan", plan]
    if args.mem is not None:
        cmd += ["--mem", str(args.mem)]
    if args.trust_remote_code:
        cmd += ["--trust-remote-code"]
    # TensorRT-LLM's MPI orchestrator: under `mpirun -n 1` (a singleton fails
    # with Open MPI 5).
    if args.engine == "trtllm" and shutil.which("mpirun"):
        cmd = ["mpirun", "-n", "1", "--oversubscribe"] + cmd
    log = result.replace(".json", ".log")
    code = run(cmd, log, args.timeout)
    if code or not os.path.isfile(result):
        fail(f"{args.engine}: exit {code} (see {log})", 1)
    with open(result) as f:
        r = json.load(f)
    return {k: r[k] for k in ("version", "prefill_ms", "mean_ms", "mean1_ms", "base",
                              "chunked_prefill", "kv_short")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="legato-baseline", description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", choices=ENGINES, required=True)
    ap.add_argument("--model", required=True, help="the model's Hugging Face id")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--output", type=int, default=128)
    ap.add_argument("--out", default="baseline_results", help="the results' directory")
    ap.add_argument("--mem", type=float, default=None,
                    help="the engine's GPU memory fraction (default: its own; llm_step 0.85)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds a process")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)
    if args.output < 3:
        fail("--output at least 3")
    from .prompts import model_tag, tokenizer, word_prompts
    os.makedirs(args.out, exist_ok=True)
    tok = tokenizer(args.model)
    prompts = word_prompts(args.length, args.batch, tok)
    stem = f"{args.engine}_{model_tag(args.model)}_in{args.length}_out{args.output}_b{args.batch}"
    got = sglang(args, prompts, tok, stem) if args.engine == "sglang" else llm_step(args, prompts,
                                                                                    stem)
    record = {"tool": f"legato-baseline {VERSION}", "engine": args.engine, "model": args.model,
              "batch": args.batch, "length": args.length, "output": args.output,
              "prompts": "words", "ms_per_step": round(got["mean_ms"], 3), **got,
              "device": device()}
    with open(os.path.join(args.out, f"{stem}.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record, indent=1), flush=True)
    print(f"legato-baseline: {got['version']} {args.model.split('/')[-1]} B{args.batch} "
          f"L{args.length} O{args.output}: {got['mean_ms']:.3f} ms/step (mean)", flush=True)


if __name__ == "__main__":
    main()

"""Decode step time on vLLM or TensorRT-LLM (its PyTorch backend), run in
that engine's own environment by legato-baseline (as SGLang's one-batch
benchmark is for SGLang). One process a model, its cases in turn (the
model loaded once):

    python -m legato_tools.llm_step --engine vllm --model Qwen/Qwen3-8B \
        --plan plan.json

plan.json: [{"ids": <json file: a list of token id lists>, "output": O,
"result": <json file to write>}, ...]. The engine is built once for the
plan's largest batch, context (L + O) and prefill (B x L tokens, at most
--max-tokens: a larger case's prefill in chunks), its CUDA graphs for every
batch of the plan.

A case as SGLang's static batch: B requests (Legato's word prompts as token
ids: the same ids for every engine), prefilled whole where B x L fits the
token budget, then O tokens greedy with the EOS ignored (every request runs
O steps). Timed: a warm-up generate at a batch's first case, then the best
of --repeats generates of 1 token (the prefill and the first token) and of O
tokens (one above 256 tokens); mean step = (O-run - 1-run) / (O - 1), as
SGLang's (total - prefill) / (O - 1). Each case's result is written when it
ends (a failed process keeps the cases before).
"""

import argparse
import json
import os
import time


def vllm_engine(args, batch, context, tokens, batches):
    import vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              trust_remote_code=args.trust_remote_code, seed=0,
              max_model_len=context, max_num_seqs=batch, max_num_batched_tokens=tokens,
              gpu_memory_utilization=args.mem, enable_prefix_caching=False)

    def run(prompts, n):
        params = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        out = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        return [len(o.outputs[0].token_ids) for o in out]
    try:                    # the KV cache's tokens (a case above it is not one batch)
        cache = llm.llm_engine.vllm_config.cache_config
        run.kv_tokens = cache.num_gpu_blocks * cache.block_size
    except Exception:
        run.kv_tokens = None
    run.active = None
    return run, f"vllm {vllm.__version__}"


def trtllm_engine(args, batch, context, tokens, batches):
    import tensorrt_llm
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
    # LEGATO_TRTLLM_ORCHESTRATOR [mpi: TRT-LLM's default], or another
    # orchestrator_type ("rpc" still spawned through MPI and hung on a B300;
    # legato-baseline runs this under mpirun -n 1 instead).
    orch = os.environ.get("LEGATO_TRTLLM_ORCHESTRATOR", "mpi")
    extra = {} if orch == "mpi" else {"orchestrator_type": orch}
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1, **extra,
              trust_remote_code=args.trust_remote_code,
              max_batch_size=batch, max_seq_len=context, max_num_tokens=tokens,
              kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=args.mem,
                                            enable_block_reuse=False),
              cuda_graph_config=CudaGraphConfig(batch_sizes=sorted(set(batches))),
              enable_iter_perf_stats=True)

    def stats():
        """The iteration stats since the last call (dicts)."""
        try:
            got = llm.get_stats(timeout=2)
        except Exception:
            return []
        return [json.loads(s) if isinstance(s, str) else s for s in got]

    def run(prompts, n):
        stats()                                                  # drain
        params = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        out = llm.generate(prompts, params, use_tqdm=False)
        # BL4: the most requests decoding at once (< B: the KV cache held
        # fewer, the rest queued) and the KV cache's tokens.
        its = stats()
        active = [s.get("numActiveRequests") for s in its if s.get("numActiveRequests") is not None]
        run.active = max(active) if active else None
        kv = next((s["kvCacheStats"] for s in its if s.get("kvCacheStats")), None)
        if kv and kv.get("maxNumBlocks") and kv.get("tokensPerBlock"):
            run.kv_tokens = kv["maxNumBlocks"] * kv["tokensPerBlock"]
        return [len(o.outputs[0].token_ids) for o in out]
    run.kv_tokens = run.active = None
    return run, f"tensorrt_llm {tensorrt_llm.__version__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("vllm", "trtllm"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--mem", type=float, default=0.85, help="the GPU memory fraction")
    ap.add_argument("--max-tokens", type=int, default=131072,
                    help="the prefill token budget's cap (L 1024 x B 128)")
    ap.add_argument("--base", type=int, default=32,
                    help="the base run's tokens (at most O / 4): mean step = "
                         "(O-run - base-run) / (O - base); 1 is BL2's")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()
    with open(args.plan) as f:
        plan = json.load(f)
    for case in plan:
        with open(case["ids"]) as f:
            case["prompts"] = json.load(f)
        case["batch"] = len(case["prompts"])
        case["input"] = max(len(p) for p in case["prompts"])
    batches = [c["batch"] for c in plan]
    # Exactly L + O (OLMoE's 4096 and Gemma-2's 8192 positions: no margin).
    context = max(c["input"] + c["output"] for c in plan)
    tokens = max(8192, min(args.max_tokens, max(c["batch"] * c["input"] + c["batch"]
                                                for c in plan)))
    make = vllm_engine if args.engine == "vllm" else trtllm_engine
    run, version = make(args, max(batches), context, tokens, batches)
    warmed = set()
    for case in plan:
        prompts, output = case["prompts"], case["output"]

        def timed(n):
            start = time.perf_counter()
            lengths = run(prompts, n)
            return time.perf_counter() - start, lengths

        if case["batch"] not in warmed:
            timed(output)                                       # warm-up
            warmed.add(case["batch"])
        one = min(timed(1)[0] for _ in range(args.repeats))
        # BL4: the step from a base run of `base` tokens, not 1: the engines
        # start a request's decode while others' prefill chunks run, so a
        # 1-token base hides decode steps in the prefill (O 128's step low).
        base = max(1, min(args.base, output // 4))
        based = one if base == 1 else min(timed(base)[0] for _ in range(args.repeats))
        runs = [timed(output) for _ in range(args.repeats if output <= 256 else 1)]
        total = min(t for t, _ in runs)
        record = {"engine": args.engine, "version": version, "batch": case["batch"],
                  "input": case["input"], "output": output, "prefill_ms": 1000 * one,
                  "base": base, "base_ms": 1000 * based,
                  "total_ms": 1000 * total, "mean_ms": 1000 * (total - based) / (output - base),
                  "mean1_ms": 1000 * (total - one) / (output - 1),
                  "generated_lengths": sorted(set(runs[0][1])),
                  "chunked_prefill": case["batch"] * case["input"] + case["batch"] > tokens,
                  "kv_tokens": run.kv_tokens, "max_active": run.active,
                  "kv_short": ((run.kv_tokens is not None and
                                case["batch"] * (case["input"] + output) > run.kv_tokens)
                               or (run.active is not None and run.active < case["batch"]))}
        with open(case["result"], "w") as f:
            json.dump(record, f)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()

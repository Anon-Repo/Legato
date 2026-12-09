# Legato: test release

This repository lets you run and measure Legato, a decode engine for large
language models, on your own GPU, without its source code. This release,
`v1`, runs on NVIDIA Hopper (H100) and Blackwell (B300) GPUs, with the
same image, tools and steps on both. You get:

- **the image** `legato.sif` (Apptainer; package `legato` of this
  account, tag `v1`): all of Legato's code, packaged and compiled: the
  runtime (a compiled binary module), the tools and every Python package
  they need. Nothing else to install or build to run Legato (the baselines
  below have environments of their own);
- **the artifacts**: Legato's prebuilt engines for 12 models, one download a
  model and GPU (`legato-fetch`, from this repository's release `v1`);
- **the tools** (open source; already in the image, `python/legato_tools/`
  is a copy to read):
  `legato-bench` (time per decode step), `legato-check` (correctness against
  Hugging Face references), `legato-compare` (tables), `legato-fetch`;
- **baseline scripts** (`baselines/`): SGLang 0.5.18, vLLM 0.34.0 and
  TensorRT-LLM 1.3.0 at the versions we measured, on the same prompts and
  by the same method.

## Requirements

- An NVIDIA H100 with 132 SMs (H100 SXM5 80 GB or H100 NVL 94 GB) or an
  NVIDIA B300 (148 SMs). H100 PCIe (114 SMs) is not supported.
- NVIDIA driver R580 or later (CUDA 13); the image brings its own CUDA
  runtime, PyTorch and FlashInfer.
- [Apptainer](https://apptainer.org) 1.3 or later (no root needed).
- Disk: 2.9 GB for the image, 70 - 130 MB of artifacts a model, and the
  models' Hugging Face checkpoints (you download them yourself; Llama models
  need their licence accepted on huggingface.co and `hf auth login`).

## Quick start

```bash
git clone https://github.com/Anon-Repo/Legato && cd Legato

# 1. The image (2.9 GB) and its checksum
apptainer pull legato.sif oras://ghcr.io/anon-repo/legato:v1
sha256sum -c legato.sif.sha256

# 2. A model's checkpoint (into your Hugging Face cache) and Legato's artifacts
#    for it (into ~/.cache/legato/artifacts)
apptainer exec legato.sif hf download Qwen/Qwen3-8B
apptainer exec legato.sif legato-fetch --model Qwen/Qwen3-8B

# 3. Time per decode step: 32 requests, prompts of 1024 tokens, 128 tokens out
apptainer exec --nv legato.sif legato-bench --model Qwen/Qwen3-8B \
    --batch 32 --length 1024 --output 128 --json results/legato_Qwen3-8B_b32.json

# 4. Correctness (6 cases, about 5 minutes)
apptainer exec --nv legato.sif legato-check --model Qwen/Qwen3-8B
```

`legato-fetch --list` shows the models of the release; `legato-bench --list`
the ones fetched and their configurations. Every tool takes `--help`.

The tools write nothing but the artifacts (`~/.cache/legato/artifacts`, or
`$LEGATO_ARTIFACTS`) and the files you name (`--json`, `--out`). Once the
checkpoints and artifacts are downloaded, no network access is needed.

## Models and configurations

| Model | Hugging Face id | Weights |
|---|---|---|
| Llama-3.2-1B | meta-llama/Llama-3.2-1B-Instruct | BF16 |
| Llama-3.2-3B | meta-llama/Llama-3.2-3B-Instruct | BF16 |
| Mistral-7B | mistralai/Mistral-7B-Instruct-v0.3 | BF16 |
| Llama-3.1-8B | meta-llama/Llama-3.1-8B-Instruct | BF16 |
| Qwen3-8B | Qwen/Qwen3-8B | BF16 |
| phi-4 | microsoft/phi-4 | BF16 |
| DeepSeek-V2-Lite | deepseek-ai/DeepSeek-V2-Lite-Chat | BF16 (MoE, MLA) |
| Qwen3-30B-A3B | Qwen/Qwen3-30B-A3B | BF16 (MoE) |
| Qwen3-4B-FP8 | Qwen/Qwen3-4B-FP8 | FP8 (block-128 W8A8) |
| Qwen3-8B-FP8 | Qwen/Qwen3-8B-FP8 | FP8 (block-128 W8A8) |
| Qwen3-14B-FP8 | Qwen/Qwen3-14B-FP8 | FP8 (block-128 W8A8) |
| Qwen3-32B-FP8 | Qwen/Qwen3-32B-FP8 | FP8 (block-128 W8A8) |

Legato compiles a separate engine for each model, batch size and maximum
context. The release ships the configurations of our evaluation: batch
buckets 1, 8, 32, 48, 64, 96 and 128 (a batch runs in the smallest bucket
that holds it, its other slots empty) and context classes of 2048, 5120
and 9216 tokens (prompt + output; FP8 models: 2048). A run between buckets
or classes is a little slower than an engine compiled for it exactly.

## H100 and B300

Legato compiles a separate set of engines for each GPU architecture:
sm_90a for H100 (132 SMs) and sm_103a for B300 (148 SMs). `legato-fetch`
downloads the set for the GPU it runs on, and the runtime refuses engines
built for another GPU. The commands, the measurements and the checks are
the same on both.

## What the tools measure

**legato-bench** prefills `--batch` prompts of `--length` tokens and
decodes `--output` tokens greedily. It reports:

- `launch`: milliseconds per decode step of one launch of `--output - 1`
  steps, from the launch call to the synchronized end (launch and host
  costs included, the prefill not), the best of 3 launches;
- `marginal`: the same without the fixed launch cost;
- that every generated token is a valid id, and the GPU, driver and library
  versions.

The prompts are sequences of word tokens whose text encodes back to the same
ids, so the baselines read exactly the same inputs (`--prompts random`:
random ids instead).

**legato-check** runs 6 cases (prompts of 128 and 1024 tokens x batches of
1, 8 and 32; 1023 decode steps each) against references made with the
Hugging Face model, shipped with the artifacts:

1. *forced decoding*: Legato is fed the reference's tokens; at every step
   its choice must be within tolerance (max(0.3, 10 bf16 ulps)) of the top
   logit of an fp32 reference, and its logit errors against fp32 must be no
   worse (with a margin) than those of the bf16 Hugging Face model itself;
2. *free decoding*: Legato's own greedy tokens; each must be a valid id and
   the first difference from the reference must be a near tie.

Qwen3-30B-A3B and Qwen3-32B-FP8 have no fp32 reference (too large for one
GPU); they are judged against the bf16 reference with limits calibrated on
the models that have both (FP8 models: median error 0.625, since FP8 matrix
multiplication accumulates in fewer bits). Known deviation: Qwen3-4B-FP8
can exceed the allowed number of out-of-tolerance choices in part 1 by a
few, with logit errors still below the bf16 reference's.

**legato-compare** turns JSON records (`--json` of legato-bench, the
baselines' records) into a table per case with the speedups.

## Baselines

```bash
bash baselines/setup.sh ~/legato_baselines sglang      # or vllm, trtllm; conda needed
CUDA_VISIBLE_DEVICES=0 LEGATO_BASELINE_OUT=results \
    bash baselines/run.sh sglang Qwen/Qwen3-8B 32 1024 128
apptainer exec legato.sif legato-compare results/
```

`setup.sh` makes one conda environment per engine with every package at
the version we measured with (`baselines/lock/`). `run.sh` measures one
case by our method: SGLang through its one-batch benchmark, vLLM and
TensorRT-LLM through their Python APIs with CUDA graphs; the mean decode
step.

## What is in the image

All of Legato's code is packaged and compiled in the image: you need only
Apptainer, the NVIDIA driver, the models' checkpoints and Legato's
artifacts (`legato-fetch`), no pip install and no build. It holds the
runtime (a compiled binary module, no Python source), the tools, Python
3.12 with PyTorch 2.13
(CUDA 13.0), FlashInfer 0.6.17 and Hugging Face transformers
(`legato.requirements.lock` lists every package). No compiler and no
source code of Legato's compiler are included; the engines are compiled
GPU code (SASS only). The tools in this repository are open source
(Apache-2.0, `LICENSE`); see `NOTICE` for third-party code.

## Troubleshooting

- *no artifacts for <model>*: run `legato-fetch --model <id>` first.
- *the checkpoint is not in the local Hugging Face cache*: `hf download <id>`
  (run it in the image as above, or with your own `hf`); a cache outside
  your home needs `--bind <dir>` and `HF_HUB_CACHE`.
- *driver too old / GPU not supported*: see Requirements.
- Please report problems as issues of this repository.
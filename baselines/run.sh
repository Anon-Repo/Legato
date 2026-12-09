#!/usr/bin/env bash
# Legato baselines: one case on one engine, in the environment setup.sh made
# (legato_tools.baseline: the paper's word prompts and method; a JSON record
# per case for legato-compare).
#
#   bash release/baselines/run.sh <engine> <model> <batch> <length> [output]
#     engine   sglang, vllm or trtllm; output: default 128 tokens
#   LEGATO_BASELINES      the environments' prefix (default ~/legato_baselines)
#   LEGATO_BASELINE_OUT   the records' directory (default baseline_results)
#   CUDA_VISIBLE_DEVICES  the GPU (one)
#
# The model must be in the local Hugging Face cache (as for legato-bench).
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,13p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=${LEGATO_BASELINES:-$HOME/legato_baselines}/$1
[ -x "$ENV/bin/python" ] || { echo "run: no $1 environment in $ENV: release/baselines/setup.sh" >&2; exit 1; }
# legato_tools from this repository (the engines' own packages from ENV):
# python/ beside baselines/ (the public repository) or two levels up.
PY=$HERE/../python
[ -d "$PY/legato_tools" ] || PY=$HERE/../../python
# ENV/bin first on PATH: TensorRT-LLM's mpirun.
PATH="$ENV/bin:$PATH" PYTHONPATH="$PY" PYTHONNOUSERSITE=1 \
  exec "$ENV/bin/python" -m legato_tools.baseline --engine "$1" --model "$2" --batch "$3" \
  --length "$4" --output "${5:-128}" --out "${LEGATO_BASELINE_OUT:-baseline_results}"
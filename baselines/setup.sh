#!/usr/bin/env bash
# Legato baselines: one conda environment per engine (SGLang 0.5.18, vLLM
# 0.34.0, TensorRT-LLM 1.3.0), every pip package at the version the paper
# measured with (lock/<engine>.txt: pip freeze of the measuring machine's
# environments; lock/summary.txt their Python, torch and CUDA).
#
#   bash release/baselines/setup.sh [prefix] [engine ...]
#     prefix   default ~/legato_baselines (an environment per engine in it)
#     engine   sglang, vllm, trtllm (default all three)
#   LEGATO_PIP_CACHE   pip's download cache, shared by the three (default
#                      <prefix>/pip-cache)
#
# Needs conda or mamba (conda-forge only: Python, and for TensorRT-LLM
# Open MPI and mpi4py) and an NVIDIA driver for CUDA 13 (R580 or later).
# Then: release/baselines/run.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PREFIX=${1:-$HOME/legato_baselines}
[ $# -gt 0 ] && shift
ENGINES=${*:-sglang vllm trtllm}
CACHE=${LEGATO_PIP_CACHE:-$PREFIX/pip-cache}
CONDA=$(command -v mamba || command -v conda || echo "${CONDA_EXE:-}")
[ -n "$CONDA" ] || { echo "setup: conda or mamba needed on PATH" >&2; exit 1; }
mkdir -p "$PREFIX" "$CACHE"

for e in $ENGINES; do
  case $e in
    sglang) py=3.10; more=(); index=(); check="import sglang as m" ;;
    vllm)   py=3.12; more=(); index=(); check="import vllm as m" ;;
    # mpi4py from conda-forge with its Open MPI (the measuring machine's
    # was; its lock line is a file URL); tensorrt_llm from NVIDIA's index.
    trtllm) py=3.12; more=(openmpi mpi4py); index=(--extra-index-url https://pypi.nvidia.com)
            check="import tensorrt_llm as m" ;;
    *) echo "setup: unknown engine $e (sglang, vllm, trtllm)" >&2; exit 1 ;;
  esac
  env=$PREFIX/$e
  s=$(date +%s)
  if [ ! -x "$env/bin/python" ]; then
    "$CONDA" create -y -q -p "$env" -c conda-forge --override-channels "python=$py" pip \
      ${more[@]+"${more[@]}"} > "$PREFIX/$e.conda.log" 2>&1 \
      || { tail -n 20 "$PREFIX/$e.conda.log"; echo "setup: $e: conda create failed" >&2; exit 1; }
  fi
  grep -v ' @ file:' "$HERE/lock/$e.txt" > "$PREFIX/$e.lock"
  "$env/bin/python" -m pip install --cache-dir "$CACHE" ${index[@]+"${index[@]}"} \
    -r "$PREFIX/$e.lock" > "$PREFIX/$e.pip.log" 2>&1 \
    || { tail -n 20 "$PREFIX/$e.pip.log"; echo "setup: $e: pip install failed ($PREFIX/$e.pip.log)" >&2; exit 1; }
  PATH="$env/bin:$PATH" "$env/bin/python" -c "$check; import sys, torch
torch.ones(1, device='cuda').add_(1)
print('setup: $e', m.__version__, '| python', sys.version.split()[0], '| torch', torch.__version__,
      'CUDA', torch.version.cuda, '| $(( ($(date +%s) - s) ))s')" 2>&1 | tail -n 1
  "$env/bin/python" -m pip freeze --exclude-editable > "$PREFIX/$e.freeze.txt"
  if ! diff -q <(grep -v ' @ file:' "$HERE/lock/$e.txt" | sort -f) \
                <(grep -v ' @ file:' "$PREFIX/$e.freeze.txt" | sort -f) > /dev/null; then
    echo "setup: $e: installed packages differ from lock/$e.txt:"
    diff <(grep -v ' @ file:' "$HERE/lock/$e.txt" | sort -f) \
         <(grep -v ' @ file:' "$PREFIX/$e.freeze.txt" | sort -f) | grep '^[<>]' | head -n 20
  fi
done
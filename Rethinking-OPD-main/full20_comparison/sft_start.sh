#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/opsd_full20/inputs/deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 HF_HUB_OFFLINE=1
python -c 'from full20_comparison.common import setup; setup()'
start=1
while [[ -f "$(printf 'full20_comparison/run/sft/step_%02d/complete.json' "$start")" ]]; do ((++start)); done
if ((start<=20)); then
    exec python -u -m torch.distributed.run --standalone --nproc-per-node=8 --module full20_comparison.train sft "$start" 20
fi

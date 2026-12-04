"""Shared, CPU-only experiment specification."""
import json
import os
from pathlib import Path

from opsd_full20.common import CFG, ROOT, HERE, RUN, BASE, checkpoint, rows, write

OUT = ROOT/'full20_comparison/run/supplement'
MODULE = 'full20_comparison.supplement'
STEPS = (0, 20, 10, *range(11,20), 5)
SHARDS = 8
UNIT = 'qwen17b-opsd-holdout-validation.service'
VLLM = '/home/star/miniconda3/envs/vllm_serve/bin/python'
PYTHON = '/home/star/miniconda3/bin/python'


def read(path):
    return json.loads(path.read_text())


def tasks():
    for stage, steps in [('endpoints', (0,20)), ('interval', (10,*range(11,20))), ('early', (5,))]:
        for step in steps:
            kinds = ('teacher','student','greedy') if 11 <= step <= 19 else ('teacher',)
            for role in kinds:
                for shard in range(SHARDS if role != 'greedy' else 1):
                    yield stage, f'{role}-{step:02d}-{shard}'
        yield stage, f'publish-{stage}'
        if stage=='interval':
            # Reuse the frozen initial anchor arrays and endpoint diagnostics.
            for step in range(11,20):
                yield stage, f'geometry-{step:02d}'
            yield stage, 'publish-geometry'


def receipt(job):
    return OUT/'receipts'/f'{job}.json'


def environment():
    return dict(PYTHONPATH=os.pathsep.join([str(ROOT),str(HERE/'inputs/deps')]),
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', NCCL_P2P_DISABLE='1',
                VLLM_CACHE_ROOT=str(HERE/'inputs/vllm_cache'), NCCL_IB_DISABLE='1',
                VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_NO_USAGE_STATS='1', MPLBACKEND='Agg')

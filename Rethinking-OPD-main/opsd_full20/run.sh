#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/opsd_full20/inputs/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m opsd_full20.download
python -m opsd_full20.prepare
python -m opsd_full20.verify_splits
python -m unittest -v opsd_full20.test_protocol
exec python -u -m opsd_full20.run_experiment

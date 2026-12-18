#!/usr/bin/env bash
# Reproduce everything for task 2.8 (training, baselines, test predictions, metrics, figures).
# Env: python 3.11 with requirements.txt (base) + pymatgen/jarvis-tools installed --no-deps into ./_pkgs:
#   pip install --no-deps --target _pkgs -r requirements_pkgs.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export DATA_DIR=${DATA_DIR:-$PWD/data/huggingface_microscopygpt-c2db-stem/data}
if [ ! -d _pkgs/pymatgen ]; then "$PY" -m pip install --no-deps --target _pkgs -r requirements_pkgs.txt; fi
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 EPOCHS=${EPOCHS:-40}
"$PY" -I main.py 2>&1 | tee run.log
# report figures (source data + model behaviour) from the data and saved predictions only, no retraining
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$PY" -I make_figures.py 2>&1 | tee -a run.log
# final method: layer-thickness rescaling of the retrieved templates; then the RMSD diagnosis (analysis only)
"$PY" -I thickness_correction.py 2>&1 | tee -a run.log
"$PY" -I diagnose_rmsd.py 2>&1 | tee -a run.log

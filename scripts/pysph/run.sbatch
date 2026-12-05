#!/bin/bash
# Regenerate and convert all eight PySPH cases, one array task per case (adapt partition/QoS to your cluster).
#   sbatch scripts/pysph/run.sbatch OUT_ROOT        -> OUT_ROOT/raw/<case>/  and  OUT_ROOT/pysph_<case>.h5part
#SBATCH --job-name=pysph
#SBATCH --array=0-7
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=01:30:00
set -euo pipefail
CASES=(1_1 1_7 1_18 1_21 1_22 1_23 1_24 1_25)
CASE=${CASES[$SLURM_ARRAY_TASK_ID]}
OUT=$1
REPO=${REPO:-$SLURM_SUBMIT_DIR}
PY=${PY:-python}          # an environment with pysph==1.0b2, h5py, numpy
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$PY "$REPO/scripts/pysph/generate.py" "$CASE" "$OUT/raw/$CASE"
$PY "$REPO/scripts/pysph/to_h5part.py" "$OUT/raw/$CASE" "$OUT/pysph_$CASE.h5part"

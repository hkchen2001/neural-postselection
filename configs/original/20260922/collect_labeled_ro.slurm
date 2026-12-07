#!/bin/bash
# 20260922 -- label-stratified streaming collection with a NOISY hidden final layer:
# 15 cells = d in {5,7,9} x p in {0.025, 0.02, 0.015, 0.01, 0.005}, q = p, p_readout = p,
# R = d block.  20260915/collect_labeled.slurm with --ro ${P} and RUN_DIR 20260922; the
# task table is 20260915's (LER 1.1-1.6x higher, so every task is cheaper than there).
# Target per cell: 1e7 CORRECT (uniform reservoir) + 1e6 WRONG (all, up to quota).
#
# One array task = one (cell, sub-task); each task owns 1/K of the cell's quota
# and its own seed (7000 + task id).  K per cell is sized from the measured
# per-core rate (390k/190k/92k shots/s at d = 5/7/9) and the block LER, so the
# heaviest tasks (d9 p0.005, LER 1.6e-6: ~1,900 core-h in total) run ~10 h each
# at the login-node rate and still fit the 23.5 h wall on a 2x slower node.
# Every task saves every 15 min and stops itself 15 min before the wall, so a
# late task delivers a partial (under-quota) file that merge_labeled.py pools
# with the rest.
#
#   task    cell           K    per-task quota (correct / wrong)
#   1-4     d5  p0.025     4    2.5e6 / 2.5e5
#   5-8     d5  p0.02      4
#   9-12    d5  p0.015     4
#   13-16   d5  p0.01      4
#   17-24   d5  p0.005     8    1.25e6 / 1.25e5
#   25-28   d7  p0.025     4
#   29-32   d7  p0.02      4
#   33-36   d7  p0.015     4
#   37-44   d7  p0.01      8
#   45-68   d7  p0.005    24    4.17e5 / 4.17e4
#   69-72   d9  p0.025     4
#   73-76   d9  p0.02      4
#   77-84   d9  p0.015     8
#   85-108  d9  p0.01     24
#   109-308 d9  p0.005   200    5e4 / 5e3
#
#   sbatch 20260922/collect_labeled_ro.slurm         (user submits)
#SBATCH --job-name=collect_labeled_ro
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260922/logs/%x_%a.txt
#SBATCH --array=1-308
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=23:30:00

set -euo pipefail
export PS1="${PS1:-}"

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"
SCRATCH="/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
RUN_DIR="${SCRATCH}/20260922"
N_CORRECT_CELL="${N_CORRECT_CELL:-1e7}"
N_WRONG_CELL="${N_WRONG_CELL:-1e6}"

# cell table: "d p K" in array order
CELLS=(
  "5 0.025 4" "5 0.02 4" "5 0.015 4" "5 0.01 4" "5 0.005 8"
  "7 0.025 4" "7 0.02 4" "7 0.015 4" "7 0.01 8" "7 0.005 24"
  "9 0.025 4" "9 0.02 4" "9 0.015 8" "9 0.01 24" "9 0.005 200"
)
TASK="${SLURM_ARRAY_TASK_ID:-1}"
lo=1
DISTANCE=""; P=""; K=""; SUB=""
for c in "${CELLS[@]}"; do
  set -- $c
  hi=$((lo + $3 - 1))
  if [ "${TASK}" -ge "${lo}" ] && [ "${TASK}" -le "${hi}" ]; then
    DISTANCE=$1; P=$2; K=$3; SUB=$((TASK - lo + 1)); break
  fi
  lo=$((hi + 1))
done
if [ -z "${DISTANCE}" ]; then echo "task ${TASK} outside the cell table" >&2; exit 1; fi
NC=$(python3 -c "import math; print(math.ceil(${N_CORRECT_CELL}/${K}))")
NW=$(python3 -c "import math; print(math.ceil(${N_WRONG_CELL}/${K}))")
SEED=$((7000 + TASK))
OUT_DIR="${RUN_DIR}/collect/d${DISTANCE}_p${P}"
OUT="${OUT_DIR}/task_${SEED}.npz"

WALL_SEC="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
            | sed -n 's/.*TimeLimit=\([0-9:-]*\).*/\1/p' \
            | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4;
                              else if (NF==3) print $1*3600+$2*60+$3 }' \
            | head -n1 || true)"
case "${WALL_SEC}" in ''|*[!0-9]*) WALL_SEC=84600 ;; esac
TIME_LIMIT_SEC="${TIME_LIMIT_SEC:-$((WALL_SEC - 900))}"

mkdir -p "${OUT_DIR}" "${RUN_DIR}/logs"
cd "${PROJECT}"
module purge
module load anaconda3/2025.6
set +u
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${NEURAL_QEC_ENV}"
set -u

echo "=== job info ==="
echo "jobid=${SLURM_JOB_ID} task=${TASK} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "cell d=${DISTANCE} p=${P} K=${K} sub=${SUB} seed=${SEED} quota correct=${NC} wrong=${NW} time_limit=${TIME_LIMIT_SEC}s"
echo "out=${OUT}"

python stratified_data/collect_labeled.py --d "${DISTANCE}" --p "${P}" --ro "${P}" \
  --n-correct "${NC}" --n-wrong "${NW}" --seed "${SEED}" --out "${OUT}" \
  --time-limit "${TIME_LIMIT_SEC}" --save-every 900 --log-every 600

echo "=== done ==="

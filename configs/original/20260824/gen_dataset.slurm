#!/bin/bash
# 20260824 — noisy-readout logical-|0> dataset, 1e8 shots per distance.
#
# One array task = one distance (1 -> d=5, 2 -> d=7, 3 -> d=9). Within a task a
# multiprocessing pool of ${SLURM_CPUS_PER_TASK} workers produces the 100 part
# files independently; each part is written atomically and skipped on a rerun,
# so a wall-time kill costs at most the parts in flight.
#SBATCH --job-name=l0nr_gen
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260824/logs/%x_%a.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=1-3

set -euo pipefail
export PS1="${PS1:-}"

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
QUANTUM_ENV="${QUANTUM_ENV:-quantum_env}"
RUN_DIR="/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260824"
DATA_DIR="${DATA_DIR:-${RUN_DIR}/data}"
LOG_DIR="${RUN_DIR}/logs"

DIST_LIST=(5 7 9)
DISTANCE="${DISTANCE:-${DIST_LIST[$((SLURM_ARRAY_TASK_ID - 1))]}}"

SHOTS="${SHOTS:-100000000}"
SHOTS_PER_PART="${SHOTS_PER_PART:-1000000}"
P="${P:-0.02}"
Q="${Q:-0.02}"
P_READOUT="${P_READOUT:-0.02}"
TIME_LIMIT_SEC="${TIME_LIMIT_SEC:-3300}"   # 55 min under the 1 h wall

mkdir -p "${DATA_DIR}" "${LOG_DIR}"
cd "${PROJECT}/20260824"

module purge
module load anaconda3/2025.6

echo "=== job info ==="
echo "jobid=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "distance=${DISTANCE} shots=${SHOTS} shots_per_part=${SHOTS_PER_PART} cpus=${SLURM_CPUS_PER_TASK}"
echo "p=${P} q=${Q} p_readout=${P_READOUT}"
echo "data_dir=${DATA_DIR}"

conda run -n "${QUANTUM_ENV}" python gen_dataset.py "${DATA_DIR}" \
  --distances "${DISTANCE}" \
  --shots "${SHOTS}" \
  --shots-per-part "${SHOTS_PER_PART}" \
  --workers "${SLURM_CPUS_PER_TASK}" \
  -p "${P}" -q "${Q}" \
  --p-readout "${P_READOUT}" \
  --time-limit-sec "${TIME_LIMIT_SEC}"

echo "=== done ==="

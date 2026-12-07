#!/bin/bash
# 20260718 — Train the 3D Bell confidence gate (bell3d) on a full A100-80GB:
# d = 9, 11 (MIG throughput cannot finish one epoch inside the 24 h wall for
# these; see train_bell3d_mig.slurm for d = 5, 7).
#
# Twin of train_bell3d_mig.slurm with the #SBATCH header retargeted (same
# reason as 20260529/train_a100.slurm: A100 jobs must leave the partition
# unset and select the tier via --constraint=gpu80; Della rejects an explicit
# --partition=gpu).
#
# Batch ladder measured by 20260718/bell3d_mem_probe_gpu80.py on an
# A100-SXM4-80GB — NOTE the smaller batch is FASTER at both distances:
#   d9  batch 2048 (29.9 GiB, 4552/s ~ 6 h/epoch;  4096 = 59.8 GiB, 3914/s)
#   d11 batch 1024 (26.3 GiB, 2853/s ~ 10 h/epoch; 2048 = 52.7 GiB, 2333/s)
#
# Submit (see readme.md):
#   DISTANCE=9  sbatch -J bell3d_nn_d9  20260718/train_bell3d_a100.slurm
#   DISTANCE=11 sbatch -J bell3d_nn_d11 20260718/train_bell3d_a100.slurm
# On a wall-time kill, resubmit the identical line (--auto-resume).
#SBATCH --job-name=bell3d_nn_a100
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260718/logs/%x.txt
#SBATCH --constraint=gpu80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail
export PS1="${PS1:-}"

if [ -z "${DISTANCE:-}" ]; then
  echo "ERROR: set DISTANCE env var, e.g.  DISTANCE=9 sbatch -J bell3d_nn_d9 20260718/train_bell3d_a100.slurm" >&2
  exit 1
fi

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
BELL_BASE="${BELL_BASE:-/scratch/gpfs/SARANGG/hc3285/logical_bell_stim}"
DATA_DIR="${DATA_DIR:-${BELL_BASE}/20260717/online_data}"
OUT_DIR="${OUT_DIR:-${BELL_BASE}/20260718/bell3d_models}"
LOG_DIR="${BELL_BASE}/20260718/logs"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"

# Probed gpu80 ladder (bell3d_mem_probe_gpu80.py); BATCH_SIZE env overrides.
case "${DISTANCE}" in
  9)  DEF_BATCH=2048 ;;
  11) DEF_BATCH=1024 ;;
  *)  DEF_BATCH=1024 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEF_BATCH}}"
EPOCH_NUM_CHUNKS="${EPOCH_NUM_CHUNKS:-1}"
EPOCHS="${EPOCHS:-10}"
VAL_FRACTION="${VAL_FRACTION:-0.1}"
COMPILE_FLAG="${COMPILE_FLAG---compile}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${PROJECT}"

module purge
module load anaconda3/2025.6

set +u
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${NEURAL_QEC_ENV}"
set -u

echo "=== job info ==="
echo "jobid=${SLURM_JOB_ID:-none} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "distance=${DISTANCE} env=${NEURAL_QEC_ENV} role=bell3d-online-gate tier=gpu80"
echo "epochs=${EPOCHS} chunks=${EPOCH_NUM_CHUNKS} batch=${BATCH_SIZE} val_fraction=${VAL_FRACTION} compile='${COMPILE_FLAG}'"
echo "data_dir=${DATA_DIR}  out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

python logical_bell_stim/bell3d/train.py \
  "${DATA_DIR}/d${DISTANCE}/frameI/bell3d_online_d${DISTANCE}_*.npz" \
  --val-fraction "${VAL_FRACTION}" \
  --output "${OUT_DIR}/d${DISTANCE}_bell3d_online.pt" \
  --epochs "${EPOCHS}" \
  --epoch-num-chunks "${EPOCH_NUM_CHUNKS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --amp bf16 \
  --channels-last \
  ${COMPILE_FLAG} \
  --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
  --seed 1 \
  --auto-resume

echo "=== done ==="

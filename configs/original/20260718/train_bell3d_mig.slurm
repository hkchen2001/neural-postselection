#!/bin/bash
# 20260718 — Train the 3D Bell confidence gate (bell3d) on MIG: d = 5, 7 ONLY.
#
# Input = measured syndrome volume (2 patch channels x rounds x (d+1)^2 even
# grid; the perfect readout layer is structurally withheld by bell3d/data.py).
# Target = mwpm_agree from the 20260717 dataset. Plain BCE -> calibrated
# postselection score; Bell3DConfidenceCNN = the 20260529 Cascade 3D CNN with
# in_channels=2.
#
# d=9/d=11 run here CHUNKED: a full MIG epoch (31 h / 55 h at 818 / 455
# samples/s) exceeds the 24 h wall and auto-resume is epoch-granular, so their
# EPOCH_NUM_CHUNKS defaults make each chunk-epoch fit one wall (d9 chunks=2
# ~18.7 h incl. val, d11 chunks=4 ~19.8 h incl. val). One resubmit per
# chunk-epoch; NOTE at 10 "epochs" d9 sees 5 full data passes, d11 only 2.5.
# train_bell3d_a100.slurm is the faster alternative for these two.
#
# Batch ladder + chunks measured by 20260718/bell3d_mem_probe.py on 1g.10gb
# (peaks 6.00 / 7.46 / 7.52 / 6.61 GiB): d5 2048, d7 1024, d9 512, d11 256.
#
# Submit (see readme.md):
#   DISTANCE=5  sbatch -J bell3d_nn_d5  20260718/train_bell3d_mig.slurm
#   DISTANCE=7  sbatch -J bell3d_nn_d7  20260718/train_bell3d_mig.slurm
#   DISTANCE=9  sbatch -J bell3d_nn_d9  20260718/train_bell3d_mig.slurm
#   DISTANCE=11 sbatch -J bell3d_nn_d11 20260718/train_bell3d_mig.slurm
# On a wall-time kill, resubmit the identical line (--auto-resume).
#SBATCH --job-name=bell3d_nn_mig
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260718/logs/%x.txt
#SBATCH --partition=mig
#SBATCH --constraint=rh9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail
export PS1="${PS1:-}"

if [ -z "${DISTANCE:-}" ]; then
  echo "ERROR: set DISTANCE env var, e.g.  DISTANCE=5 sbatch -J bell3d_nn_d5 20260718/train_bell3d_mig.slurm" >&2
  exit 1
fi

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
BELL_BASE="${BELL_BASE:-/scratch/gpfs/SARANGG/hc3285/logical_bell_stim}"
DATA_DIR="${DATA_DIR:-${BELL_BASE}/20260717/online_data}"
OUT_DIR="${OUT_DIR:-${BELL_BASE}/20260718/bell3d_models}"
LOG_DIR="${BELL_BASE}/20260718/logs"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"

# Probed MIG ladder (bell3d_mem_probe.py); BATCH_SIZE env overrides.
case "${DISTANCE}" in
  5)  DEF_BATCH=2048; DEF_CHUNKS=1 ;;
  7)  DEF_BATCH=1024; DEF_CHUNKS=2 ;;
  9)  DEF_BATCH=512;  DEF_CHUNKS=2 ;;
  11) DEF_BATCH=256;  DEF_CHUNKS=4 ;;
  *)  echo "ERROR: unsupported DISTANCE=${DISTANCE} (expected 5|7|9|11)" >&2
      exit 1 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEF_BATCH}}"
EPOCH_NUM_CHUNKS="${EPOCH_NUM_CHUNKS:-${DEF_CHUNKS}}"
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
echo "distance=${DISTANCE} env=${NEURAL_QEC_ENV} role=bell3d-online-gate partition=mig"
echo "epochs=${EPOCHS} chunks=${EPOCH_NUM_CHUNKS} batch=${BATCH_SIZE} val_fraction=${VAL_FRACTION} compile='${COMPILE_FLAG}'"
echo "data_dir=${DATA_DIR}  out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

python logical_bell_stim/bell3d/train.py \
  "${DATA_DIR}/d${DISTANCE}/frameI/bell3d_online_d${DISTANCE}_*.npz" \
  --input-format "${INPUT_FORMAT:-raw}" \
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
  --num-workers "${SLURM_CPUS_PER_TASK:-1}" \
  --seed 1 \
  --auto-resume

echo "=== done ==="

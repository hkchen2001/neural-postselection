#!/bin/bash
# 20260824 — CNN vs CNN+temporal-attention ablation on the noisy-readout dataset.
#
# ARCH selects the only thing that differs between the two arms:
#   ARCH=cnn       3D CNN backbone -> global pool -> MLP        (ablation baseline)
#   ARCH=cnn_attn  same backbone   -> temporal attention -> MLP (the model under test)
#
# Both arms share train_attn.py, the loader, the BCEWithLogits objective and the
# epoch loop imported from neural_postselection/train.py.
#
# Submit (see readme.md):
#   DISTANCE=5 ARCH=cnn      sbatch -J l0attn_cnn_d5  20260824/train_attn_mig.slurm
#   DISTANCE=5 ARCH=cnn_attn sbatch -J l0attn_attn_d5 20260824/train_attn_mig.slurm
#SBATCH --job-name=l0_attn
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260824/logs/%x.txt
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

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"
RUN_DIR="/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260824"
DATA_DIR="${DATA_DIR:-${RUN_DIR}/data}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/models_attn}"
LOG_DIR="${RUN_DIR}/logs"
P="${P:-0.02}"
Q="${Q:-0.02}"
P_READOUT="${P_READOUT:-0.02}"
ARCH="${ARCH:-cnn_attn}"

# Per-distance batch, measured on a 1g.10gb MIG slice with the production flags
# (compile + channels_last + bf16); see readme.md. Throughput is flat in batch
# on this slice, so these are chosen for headroom, not for speed.
# model C (st_*) has its own measured ladder: 4096/2048/1024 at 3540/5259/5871 MiB,
# and its own head count: D=192 with 6 heads (head_dim 32), not the 4 that the
# small temporal-attention model uses.
DEFAULT_HEADS=4
if [ "${ARCH}" = "st_attn" ] || [ "${ARCH}" = "st_cnn" ]; then
  DEFAULT_HEADS=6
  case "${DISTANCE:-}" in
    5) DEFAULT_BATCH=4096 ;;
    7) DEFAULT_BATCH=2048 ;;
    *) DEFAULT_BATCH=1024 ;;
  esac
else
  case "${DISTANCE:-}" in
    5) DEFAULT_BATCH=2048 ;;
    7) DEFAULT_BATCH=1024 ;;
    *) DEFAULT_BATCH=512  ;;
  esac
fi

if [ -z "${DISTANCE:-}" ]; then
  echo "ERROR: set DISTANCE and ARCH, e.g.  DISTANCE=5 ARCH=cnn_attn sbatch -J l0attn_attn_d5 20260824/train_attn_mig.slurm" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${PROJECT}/20260824"

module purge
module load anaconda3/2025.6

set +u
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${NEURAL_QEC_ENV}"
set -u

echo "=== job info ==="
echo "jobid=${SLURM_JOB_ID} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "distance=${DISTANCE} arch=${ARCH} batch=${BATCH_SIZE:-${DEFAULT_BATCH}} epochs=${EPOCHS:-8} p=${P} q=${Q} p_readout=${P_READOUT}"
echo "data_dir=${DATA_DIR}"
echo "out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

python train_attn.py \
  "${DATA_DIR}/d${DISTANCE}_p${P}_q${Q}_ro${P_READOUT}_ID*.npz" \
  --output "${OUT_DIR}/d${DISTANCE}_${ARCH}.pt" \
  --arch "${ARCH}" \
  --epochs "${EPOCHS:-8}" \
  --batch-size "${BATCH_SIZE:-${DEFAULT_BATCH}}" \
  --hidden-channels "${HIDDEN_CHANNELS:-128}" \
  --depth "${DEPTH:-8}" \
  --n-heads "${N_HEADS:-${DEFAULT_HEADS}}" \
  --ffn-ratio "${FFN_RATIO:-2}" \
  --spatial-stride-stages "${SPATIAL_STRIDE_STAGES:-0}" \
  --stage-widths "${STAGE_WIDTHS:-64,96,128}" \
  --blocks-per-stage "${BLOCKS_PER_STAGE:-2,2,3}" \
  --downsample-stages "${DOWNSAMPLE_STAGES:-1}" \
  --d-model "${D_MODEL:-192}" \
  --ffn-dim "${FFN_DIM:-512}" \
  --head-hidden "${HEAD_HIDDEN:-192}" \
  --balanced-bce \
  --drop-final-layer \
  --drop-initial-layer \
  --lr "${LR:-3e-4}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --lr-schedule "${LR_SCHEDULE:-const}" \
  --lr-min "${LR_MIN:-1e-5}" \
  --lr-decay-start "${LR_DECAY_START:-1}" \
  --seed "${SEED:-1}" \
  --device cuda \
  --amp bf16 \
  --channels-last \
  --num-workers "${NUM_WORKERS:-${SLURM_CPUS_PER_TASK}}" \
  --prefetch-factor "${PREFETCH_FACTOR:-2}" \
  --compile \
  --auto-resume

echo "=== done ==="

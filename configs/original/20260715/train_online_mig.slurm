#!/bin/bash
# 20260715 — Train the ONLINE logical-Bell confidence gate on the 20260713_online
#            data (p_bell=0.1, q=0.01, even1ro-relabeled). Clone of
#            20260703/train_online_mig.slurm with only paths + distances changed.
#
# Trains logical_bell_stim/online/train.py. The net sees ONLY the layer-0
# measured syndrome (even2 channel 0; the readout layer is withheld by
# construction in online/data.py) and emits ONE logit trained with plain BCE
# against offline_agree (written by 20260713_online stage B), so
#   sigmoid(confidence_logit) = P(20260712 even1ro classifier correct | measured)
# a calibrated accept/abort postselection score, NOT a decoder. First run where
# the measured layer is CLEANER than the bell noise (q=0.01 vs p_bell=0.1).
#
# Architecture unchanged from 20260703: even2 backbone, in_channels=1,
# Linear(256->1) head, DEPTH=d+1, head 2x256 + LayerNorm, plain BCE (the new
# --disagree-*/--balanced-bce-alpha train.py flags stay OFF: a proper scoring
# rule keeps the sigmoid calibrated, which IS the postselection signal).
#
# Distances 5/7/9 only — 20260713_online dropped d=11. Batch ladder carried
# over from the 20260703/online_mem_probe.py MIG probe (grid + depth depend
# only on d, so the peaks are unchanged): d5 16384, d7 4096, d9 2048.
#
# ONE sbatch invocation PER DISTANCE (NOT a job array), matching 20260703.
# --auto-resume rolls a model+optimizer checkpoint every epoch; a wall-time
# kill is resumed from the next epoch by resubmitting the identical line.
#
# Submit (set DISTANCE; -J makes the log file %x.txt distinct) — see readme.md:
#   DISTANCE=5 sbatch -J bell_online10q01_d5 20260715/train_online_mig.slurm
#   DISTANCE=7 sbatch -J bell_online10q01_d7 20260715/train_online_mig.slurm
#   DISTANCE=9 sbatch -J bell_online10q01_d9 20260715/train_online_mig.slurm
#SBATCH --job-name=bell_online10q01_mig
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260715/logs/%x.txt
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
  echo "ERROR: set DISTANCE env var, e.g.  DISTANCE=5 sbatch -J bell_online10q01_d5 20260715/train_online_mig.slurm" >&2
  exit 1
fi

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
FRAME="${FRAME:-I}"
BELL_BASE="${BELL_BASE:-/scratch/gpfs/SARANGG/hc3285/logical_bell_stim}"
DATA_DIR="${DATA_DIR:-${BELL_BASE}/20260713_online/online_data}"          # stage-B output (input)
OUT_DIR="${OUT_DIR:-${BELL_BASE}/20260715/online_models}"                 # this run's models
LOG_DIR="${BELL_BASE}/20260715/logs"
COMPILE_FLAG="${COMPILE_FLAG---compile}"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"

# --- network defaults (env-overridable) — match 20260703 exactly
DEF_DEPTH=$((DISTANCE + 1))                  # depth = d+1
DEPTH="${DEPTH:-${DEF_DEPTH}}"
HEAD_HIDDEN_LAYERS="${HEAD_HIDDEN_LAYERS:-2}"
HEAD_HIDDEN_CHANNELS="${HEAD_HIDDEN_CHANNELS:-256}"
HEAD_NORM_FLAG="${HEAD_NORM_FLAG---head-norm}"

# MIG-safe per-distance train batch — 20260703/online_mem_probe.py ladder
# (1 ch, (d+1) grid, depth d+1, head 2x256+norm, bf16+channels_last on a
# 1g.10gb slice). The probe depends only on d/depth, not on the noise point,
# so the 20260703 numbers carry over. env BATCH_SIZE overrides.
#   d5 depth6 16384 -> 8.26 GiB   d7 depth8 4096 -> 4.62 GiB   d9 depth10 2048 -> 4.36 GiB
case "${DISTANCE}" in
  5)  DEF_BATCH=16384 ;;
  7)  DEF_BATCH=4096 ;;
  9)  DEF_BATCH=2048 ;;
  *)  DEF_BATCH=2048 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEF_BATCH}}"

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
echo "jobid=${SLURM_JOB_ID} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "cpus_per_task=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE:-N/A}"
echo "distance=${DISTANCE} frame=${FRAME} env=${NEURAL_QEC_ENV} role=online-bell-confidence partition=mig"
echo "in_channels=1(measured-even-grid) depth=${DEPTH} head_layers=${HEAD_HIDDEN_LAYERS} head_hidden=${HEAD_HIDDEN_CHANNELS} head_norm='${HEAD_NORM_FLAG}'"
echo "batch=${BATCH_SIZE} epochs=${EPOCHS:-10} chunks=${EPOCH_CHUNKS:-1} loss=BCE(offline_agree)"
echo "data_dir=${DATA_DIR}  out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

DATA_GLOB="${DATA_DIR}/d${DISTANCE}/frame${FRAME}/bell_online_d${DISTANCE}_*.npz"

# Plain BCE (no --balanced-bce, no --disagree-data): keep the gate's sigmoid
# calibrated for the postselection threshold sweep. Track val_recall_wrong and
# val_mean_prob ~= val_agree_rate (calibration; expect ~0.932/0.955/0.971 for
# d=5/7/9 at this noise point) in the log.
python logical_bell_stim/online/train.py \
  "${DATA_GLOB}" \
  --output "${OUT_DIR}/d${DISTANCE}_bell_online.pt" \
  --epochs "${EPOCHS:-10}" \
  --epoch-num-chunks "${EPOCH_CHUNKS:-1}" \
  --batch-size "${BATCH_SIZE}" \
  --hidden-channels "${HIDDEN_CHANNELS:-128}" \
  --depth "${DEPTH}" \
  --lr "${LR:-3e-4}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --target-key "${TARGET_KEY:-offline_agree}" \
  --head-hidden-layers "${HEAD_HIDDEN_LAYERS}" \
  --head-hidden-channels "${HEAD_HIDDEN_CHANNELS}" \
  ${HEAD_NORM_FLAG} \
  --val-fraction "${VAL_FRACTION:-0.1}" \
  --device cuda \
  --amp bf16 \
  --channels-last \
  --num-workers 1 \
  --prefetch-factor "${PREFETCH_FACTOR:-2}" \
  --auto-resume \
  ${COMPILE_FLAG}

echo "=== done ==="

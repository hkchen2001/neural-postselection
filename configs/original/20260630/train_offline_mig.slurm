#!/bin/bash
# 20260630 — Train the OFFLINE logical-Bell decoder on the MIG partition,
#            NEW compact even-grid representation + stronger head.
#
# Copies the 20260625 MIG settings (dedicated MIG #SBATCH header, per-distance
# one-sbatch-per-job convention, neural_qec env) but defaults to the new network:
#   * INPUT_REPR=even2  : 2-channel compact (d+1)x(d+1) even-coordinate grid with
#     X and Z checks COMBINED at their natural positions (channels = the two record
#     layers: measured, readout). Lossless vs the old 4-ch (2d+1) 'bell4' grid
#     (drops only the always-empty data-qubit rows/cols); adjacent checks become
#     1 cell apart so a 3x3 conv sees true neighbours. See data._materialize_batch.
#   * DEPTH = d+1        : depth scales with distance (was fixed 8).
#   * stronger head      : HEAD_HIDDEN_LAYERS=2, HEAD_HIDDEN_CHANNELS=256,
#     HEAD_NORM=--head-norm  (was a single Linear+SiLU hidden block).
# Same 20260624 input data (F_in=I). Every default is env-overridable.
#
# ONE sbatch invocation PER DISTANCE (NOT a job array), matching the 20260529/25
# MIG convention: each distance gets its own wall budget, and a failure / OOM /
# node-level cancel on one distance does NOT take the others down.
#
# Submit (set DISTANCE; -J makes the log file %x.txt distinct) — see readme.md:
#   DISTANCE=5  sbatch -J bell_even2_d5  20260630/train_offline_mig.slurm
#   DISTANCE=7  sbatch -J bell_even2_d7  20260630/train_offline_mig.slurm
#   DISTANCE=9  sbatch -J bell_even2_d9  20260630/train_offline_mig.slurm
#   DISTANCE=11 sbatch -J bell_even2_d11 20260630/train_offline_mig.slurm
#SBATCH --job-name=bell_even2_mig
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260630/logs/%x.txt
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
  echo "ERROR: set DISTANCE env var, e.g.  DISTANCE=5 sbatch -J bell_even2_d5 20260630/train_offline_mig.slurm" >&2
  exit 1
fi

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
RUN_DATE="${RUN_DATE:-20260630}"
DATA_DATE="${DATA_DATE:-20260624}"          # same input data as 20260625
FRAME="${FRAME:-I}"
BELL_BASE="${BELL_BASE:-/scratch/gpfs/SARANGG/hc3285/logical_bell_stim}"
DATA_DIR="${DATA_DIR:-${BELL_BASE}/${DATA_DATE}}"
OUT_DIR="${OUT_DIR:-${BELL_BASE}/${RUN_DATE}/offline_models}"
LOG_DIR="${BELL_BASE}/${RUN_DATE}/logs"
COMPILE_FLAG="${COMPILE_FLAG---compile}"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"

# --- NEW network defaults (env-overridable) --------------------------------
INPUT_REPR="${INPUT_REPR:-even2}"           # compact (d+1) even-grid, X/Z combined
DEF_DEPTH=$((DISTANCE + 1))                  # depth = d+1
DEPTH="${DEPTH:-${DEF_DEPTH}}"
HEAD_HIDDEN_LAYERS="${HEAD_HIDDEN_LAYERS:-2}"
HEAD_HIDDEN_CHANNELS="${HEAD_HIDDEN_CHANNELS:-256}"
HEAD_NORM_FLAG="${HEAD_NORM_FLAG---head-norm}"

# MIG-safe per-distance train batch, PROBED for the even2 config (2 ch, (d+1)
# grid, depth d+1, head 2x256+norm) on a 1g.10gb slice with real fwd+bwd+AdamW
# (bf16, channels_last), largest fit <= 8 GiB of 9.5 -- see 20260630/even2_mem_probe.py.
# Much larger than the 20260625 bell4 ladder because the input is ~7x lighter;
# d9/d11 are capped by depth=d+1 (activation memory), not pixels. env BATCH_SIZE overrides.
#   d5 depth6  8192 -> 4.14 GiB   d7 depth8  4096 -> 4.62 GiB
#   d9 depth10 2048 -> 4.36 GiB   d11 depth12 2048 -> 7.30 GiB
case "${DISTANCE}" in
  5)  DEF_BATCH=8192 ;;
  7)  DEF_BATCH=4096 ;;
  9)  DEF_BATCH=2048 ;;
  11) DEF_BATCH=2048 ;;
  *)  DEF_BATCH=2048 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEF_BATCH}}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-${BATCH_SIZE}}"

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
echo "distance=${DISTANCE} frame=${FRAME} env=${NEURAL_QEC_ENV} role=offline-bell-even2 partition=mig"
echo "input_repr=${INPUT_REPR} depth=${DEPTH} head_layers=${HEAD_HIDDEN_LAYERS} head_hidden=${HEAD_HIDDEN_CHANNELS} head_norm='${HEAD_NORM_FLAG}'"
echo "batch=${BATCH_SIZE} eval_batch=${EVAL_BATCH_SIZE} epochs=${EPOCHS:-10} chunks=${EPOCH_CHUNKS:-1}"
echo "data_dir=${DATA_DIR}  out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

DATA_GLOB="${DATA_DIR}/d${DISTANCE}/frame${FRAME}/bell_offline_d${DISTANCE}_*.npz"
EVAL_GLOB="${EVAL_GLOB:-${DATA_DIR}/d${DISTANCE}/frame${FRAME}/bell_offline_d${DISTANCE}_*_task9[0-9]_*.npz}"

# Plain cross-entropy (no --balanced-ce): keep the softmax calibrated for the
# postselection sweep. Watch macro_accuracy (mean per-class recall) in the log.
python logical_bell_stim/offline/train.py \
  "${DATA_GLOB}" \
  --output "${OUT_DIR}/d${DISTANCE}_bell_offline.pt" \
  --epochs "${EPOCHS:-10}" \
  --epoch-num-chunks "${EPOCH_CHUNKS:-1}" \
  --batch-size "${BATCH_SIZE}" \
  --num-classes 4 \
  --hidden-channels "${HIDDEN_CHANNELS:-128}" \
  --depth "${DEPTH}" \
  --lr "${LR:-3e-4}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --target-key label \
  --input-repr "${INPUT_REPR}" \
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

python logical_bell_stim/offline/evaluate.py \
  "${OUT_DIR}/d${DISTANCE}_bell_offline.pt" \
  "${EVAL_GLOB}" \
  --batch-size "${EVAL_BATCH_SIZE}" \
  --num-classes 4 \
  --device cuda \
  --num-workers 1 \
  --output-csv "${OUT_DIR}/d${DISTANCE}_bell_offline_thresholds.csv"

echo "=== done ==="

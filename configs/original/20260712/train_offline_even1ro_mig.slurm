#!/bin/bash
# 20260712 — Re-train the OFFLINE logical-Bell decoder on LAYER 1 (readout) ONLY.
#
# Identical to 20260630/train_offline_mig.slurm (even2: 2-channel compact even
# grid, depth d+1, 2x256 LayerNorm head, MIG, same 20260624 input data) except
# the input representation:
#   * INPUT_REPR=even1ro : 1 channel on the compact (d+1)x(d+1) even grid —
#     the READOUT record layer alone (= even2 ch1: S_A^X at X-cells, S_B^Z at
#     Z-cells). The measured layer (even2 ch0) is dropped entirely.
# Isolates how much of the 20260630 decoder's performance the readout layer
# carries on its own (the 20260712 copy-postselection run showed it carries
# most of the label information). Batch ladder unchanged from even2: the 1-ch
# input saves ~no memory because the embed conv lifts to 128 channels anyway.
#
# Also fixes the 20260630 EVAL_GLOB bug: the held-out task range depends on d
# (d5=0-99, d7=100-199, d9=200-299, d11=300-399), so the last-10-task pattern
# is derived from DISTANCE instead of hardcoding task9[0-9].
#
# ONE sbatch invocation PER DISTANCE (NOT a job array), per the MIG convention.
#
# Submit (set DISTANCE; -J makes the log file %x.txt distinct) — see readme.md:
#   DISTANCE=5  sbatch -J bell_even1ro_d5  20260712/train_offline_even1ro_mig.slurm
#   DISTANCE=7  sbatch -J bell_even1ro_d7  20260712/train_offline_even1ro_mig.slurm
#   DISTANCE=9  sbatch -J bell_even1ro_d9  20260712/train_offline_even1ro_mig.slurm
#   DISTANCE=11 sbatch -J bell_even1ro_d11 20260712/train_offline_even1ro_mig.slurm
#SBATCH --job-name=bell_even1ro_mig
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260712/logs/%x.txt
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
  echo "ERROR: set DISTANCE env var, e.g.  DISTANCE=5 sbatch -J bell_even1ro_d5 20260712/train_offline_even1ro_mig.slurm" >&2
  exit 1
fi

PROJECT="${PROJECT:-/home/hc3285/EA_partial_gap_estimation}"
RUN_DATE="${RUN_DATE:-20260712}"
DATA_DATE="${DATA_DATE:-20260624}"          # same input data as 20260625/20260630
FRAME="${FRAME:-I}"
BELL_BASE="${BELL_BASE:-/scratch/gpfs/SARANGG/hc3285/logical_bell_stim}"
DATA_DIR="${DATA_DIR:-${BELL_BASE}/${DATA_DATE}}"
OUT_DIR="${OUT_DIR:-${BELL_BASE}/${RUN_DATE}/offline_models_even1ro}"
LOG_DIR="${BELL_BASE}/${RUN_DATE}/logs"
COMPILE_FLAG="${COMPILE_FLAG---compile}"
NEURAL_QEC_ENV="${NEURAL_QEC_ENV:-neural_qec}"

# --- network: 20260630 even2 config except the 1-channel readout-only input ---
INPUT_REPR="${INPUT_REPR:-even1ro}"          # readout layer only, compact even grid
DEF_DEPTH=$((DISTANCE + 1))                  # depth = d+1
DEPTH="${DEPTH:-${DEF_DEPTH}}"
HEAD_HIDDEN_LAYERS="${HEAD_HIDDEN_LAYERS:-2}"
HEAD_HIDDEN_CHANNELS="${HEAD_HIDDEN_CHANNELS:-256}"
HEAD_NORM_FLAG="${HEAD_NORM_FLAG---head-norm}"

# Batch ladder = the probed 20260630 even2 ladder (even2_mem_probe.py). Dropping
# one input channel changes memory only in the first conv (embed lifts to 128
# channels either way), so the even2 numbers stay valid. env BATCH_SIZE overrides.
case "${DISTANCE}" in
  5)  DEF_BATCH=8192 ;;
  7)  DEF_BATCH=4096 ;;
  9)  DEF_BATCH=2048 ;;
  11) DEF_BATCH=2048 ;;
  *)  DEF_BATCH=2048 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEF_BATCH}}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-${BATCH_SIZE}}"

# Held-out last-10-task pattern per distance (d5=tasks 0-99, d7=100-199,
# d9=200-299, d11=300-399) — the 20260630 script hardcoded task9[0-9], which
# only exists for d5 and crashed the post-train evaluate step for d7/d9/d11.
case "${DISTANCE}" in
  5)  EVAL_TASK_PAT="task9[0-9]" ;;
  7)  EVAL_TASK_PAT="task19[0-9]" ;;
  9)  EVAL_TASK_PAT="task29[0-9]" ;;
  11) EVAL_TASK_PAT="task39[0-9]" ;;
  *)  echo "ERROR: no held-out task pattern known for DISTANCE=${DISTANCE}; set EVAL_GLOB" >&2; exit 1 ;;
esac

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
echo "distance=${DISTANCE} frame=${FRAME} env=${NEURAL_QEC_ENV} role=offline-bell-even1ro partition=mig"
echo "input_repr=${INPUT_REPR} depth=${DEPTH} head_layers=${HEAD_HIDDEN_LAYERS} head_hidden=${HEAD_HIDDEN_CHANNELS} head_norm='${HEAD_NORM_FLAG}'"
echo "batch=${BATCH_SIZE} eval_batch=${EVAL_BATCH_SIZE} epochs=${EPOCHS:-10} chunks=${EPOCH_CHUNKS:-1}"
echo "data_dir=${DATA_DIR}  out_dir=${OUT_DIR}"

nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

DATA_GLOB="${DATA_DIR}/d${DISTANCE}/frame${FRAME}/bell_offline_d${DISTANCE}_*.npz"
EVAL_GLOB="${EVAL_GLOB:-${DATA_DIR}/d${DISTANCE}/frame${FRAME}/bell_offline_d${DISTANCE}_*_${EVAL_TASK_PAT}_*.npz}"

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

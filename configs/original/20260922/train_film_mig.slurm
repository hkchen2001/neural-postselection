#!/bin/bash
# 20260922 — p-conditioned (FiLM) gate on the 20260922 NOISY-final-layer mixed-p shards (p_readout = p),
# one job per (distance, arm).  20260916/train_film_mig.slurm with the 20260922 data/collect/output dirs
# and INIT_CKPT = the 20260828 noisy-readout gate (trained at p = q = p_readout = 0.025, the p_ref cell).
#
#   DISTANCE   5 | 7 | 9                       (required)
#   COND       film (the model) | head (offset-only baseline) | none (rescaled gate + p offset)
#   EPOCHS     default 3  (one epoch = 5e7 shots = the five 1e7-shot train cells)
#   BATCH_PER_CELL  default 800 / 400 / 200 for d = 5 / 7 / 9 (x5 cells = 4000 / 2000 / 1000,
#              under the measured st_attn MIG ladder 4096 / 2048 / 1024; FiLM adds ~7 % params)
#   INIT_CKPT  default $S/20260828/models_st_p025/d${DISTANCE}_st_attn.pt (the noisy-readout gate, p_ref = 0.025)
#
# The script first merges any of the five cells whose summary json is missing
# (stratified_data/merge_labeled.py, ~3 s per d5 cell, ~10 s per d9 cell, ~5 GB RAM),
# then runs mixing-p-training/train_film.py with --auto-resume.
#
# Submit lines and walls: see readme.md.  logs/ and models_film/ must exist first.
#SBATCH --job-name=filmro
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260922/logs/%x.txt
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
S="/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
RUN_DIR="${S}/20260922"
DATA_DIR="${DATA_DIR:-${S}/20260922/data_mixed}"
COLLECT_DIR="${COLLECT_DIR:-${S}/20260922/collect}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/models_film}"
LOG_DIR="${RUN_DIR}/logs"
COND="${COND:-film}"
EPOCHS="${EPOCHS:-3}"
P_TRAIN="${P_TRAIN:-0.025,0.02,0.015,0.01,0.005}"

if [ -z "${DISTANCE:-}" ]; then
  echo "ERROR: set DISTANCE (and COND), e.g.  DISTANCE=5 COND=film sbatch -J filmp_film_d5 20260916/train_film_mig.slurm" >&2
  exit 1
fi
case "${DISTANCE}" in
  5) DEFAULT_BPC=800 ;;
  7) DEFAULT_BPC=400 ;;
  *) DEFAULT_BPC=200 ;;
esac
BATCH_PER_CELL="${BATCH_PER_CELL:-${DEFAULT_BPC}}"
INIT_CKPT="${INIT_CKPT:-${S}/20260828/models_st_p025/d${DISTANCE}_st_attn.pt}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${DATA_DIR}"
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
echo "distance=${DISTANCE} cond=${COND} epochs=${EPOCHS} batch_per_cell=${BATCH_PER_CELL} p_train=${P_TRAIN}"
echo "data_dir=${DATA_DIR} init_ckpt=${INIT_CKPT} out_dir=${OUT_DIR}"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

echo "=== merge (skips cells whose summary exists) ==="
IFS=',' read -r -a PS <<< "${P_TRAIN}"
for p in "${PS[@]}"; do
  if [ -f "${DATA_DIR}/d${DISTANCE}_p${p}_summary.json" ]; then
    echo "cell d${DISTANCE}_p${p}: merged already"
  else
    python stratified_data/merge_labeled.py --cell-dir "${COLLECT_DIR}/d${DISTANCE}_p${p}" --out-dir "${DATA_DIR}"
  fi
done

echo "=== train ==="
python mixing-p-training/train_film.py \
  --d "${DISTANCE}" \
  --data-dir "${DATA_DIR}" \
  --p-train "${P_TRAIN}" \
  --n-val-shards "${N_VAL_SHARDS:-1}" \
  --init-ckpt "${INIT_CKPT}" \
  --cond "${COND}" \
  --d-cond "${D_COND:-64}" \
  --p-ref "${P_REF:-0.025}" \
  --output "${OUT_DIR}/d${DISTANCE}_${COND}.pt" \
  --epochs "${EPOCHS}" \
  --batch-per-cell "${BATCH_PER_CELL}" \
  --lr "${LR:-1e-4}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --lr-schedule "${LR_SCHEDULE:-cosine}" \
  --lr-min "${LR_MIN:-1e-5}" \
  --lr-decay-start "${LR_DECAY_START:-1}" \
  --seed "${SEED:-1}" \
  --device cuda \
  --amp bf16 \
  --channels-last \
  --compile \
  --num-workers "${NUM_WORKERS:-${SLURM_CPUS_PER_TASK}}" \
  --prefetch-factor "${PREFETCH_FACTOR:-2}" \
  --auto-resume

echo "=== done ==="

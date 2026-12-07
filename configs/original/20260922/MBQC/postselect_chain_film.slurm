#!/bin/bash
# 20260922/MBQC -- the 20260910 exact-acceptance MBQC chain ladder with the
# 20260922 p-CONDITIONED gates (film / head fine-tuned from the 20260828
# noisy-readout gate on the ro = p label), the gate bound to the chain rate.
#
# 20260919/MBQC/postselect_chain_film.slurm with CKPT, RUN_DIR, proof and driver
# moved to 20260922.  Same driver, same chain circuit (p = q = p_readout = P),
# same seeds (11; 11-14 for d9/p=0.005), same ACCS 100/80/60/50/40/20 % and
# TIE_BREAK=1 as 20260910 and 20260919, so every cell is a PAIRED comparison
# with the pf gate (20260910) and the ro0-label conditioned gate (20260919).
#
# One job = one (DISTANCE, COND, P, SEED) cell.  Submit (see ../readme.md):
#   DISTANCE=5 COND=film P=0.01 N_BLOCKS_TOTAL=2e7 sbatch -J mbqcro_film_d5_p01 --time=00:40:00 \
#       20260922/MBQC/postselect_chain_film.slurm
#SBATCH --job-name=mbqc_chain_ro
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260922/MBQC/logs/%x.txt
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
SCRATCH="/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
RUN_DIR="${SCRATCH}/20260922/MBQC"

if [ -z "${DISTANCE:-}" ] || [ -z "${COND:-}" ]; then
  echo "ERROR: set DISTANCE and COND (film|head), e.g.  DISTANCE=5 COND=film P=0.01 sbatch -J mbqcro_film_d5_p01 ..." >&2
  exit 1
fi
case "${COND}" in film|head) ;; *) echo "ERROR: COND must be film or head, got ${COND}" >&2; exit 1 ;; esac

export DISTANCE COND
export P="${P:-0.01}"
export SEED="${SEED:-11}"
export CKPT="${CKPT:-${SCRATCH}/20260922/models_film/d${DISTANCE}_${COND}.pt}"
export OUT_DIR="${OUT_DIR:-${RUN_DIR}/eval}"
_SLUG="$(printf '%s' "${P}" | sed 's/^0\.//')"
export OUT="${OUT:-${OUT_DIR}/d${DISTANCE}_${COND}_chain_p${_SLUG}_s${SEED}.npz}"
export ACCS="${ACCS:-1.0,0.8,0.6,0.5,0.4,0.2}"
export TIE_BREAK="${TIE_BREAK:-1}"
export BATCH="${BATCH:-16384}"
export N_CAL="${N_CAL:-2e5}"
export CHAIN_BATCH="${CHAIN_BATCH:-8192}"
export N_BLOCKS_TOTAL="${N_BLOCKS_TOTAL:-1e12}"
export MAX_CHAINS="${MAX_CHAINS:-1e12}"
export SAVE_EVERY_SEC="${SAVE_EVERY_SEC:-300}"

WALL_SEC="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
            | sed -n 's/.*TimeLimit=\([0-9:-]*\).*/\1/p' \
            | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4;
                              else if (NF==3) print $1*3600+$2*60+$3 }' \
            | head -n1 || true)"
case "${WALL_SEC}" in
  ''|*[!0-9]*) echo "WARN: could not read TimeLimit; assuming 24 h" >&2
               WALL_SEC=86400 ;;
esac
export TIME_LIMIT_SEC="${TIME_LIMIT_SEC:-$((WALL_SEC - 300))}"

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
echo "jobid=${SLURM_JOB_ID} node=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "distance=${DISTANCE} cond=${COND} p=${P} seed=${SEED} blocks=${N_BLOCKS_TOTAL} accs=${ACCS} tie_break=${TIE_BREAK}"
echo "wall=${WALL_SEC}s time_limit=${TIME_LIMIT_SEC}s ckpt=${CKPT}"
nvidia-smi || true

echo "=== stitch identity proof (A=100% must reproduce stim) ==="
N=100000 python 20260831/MBQC/test_stitch_identity.py
echo "=== chain scorer proof for the p-conditioned gate (at the cell's own rate) ==="
python 20260922/MBQC/smoke_chain_film.py

echo "=== chain postselection (exact acceptance, gate bound to p=${P}) ==="
python 20260922/MBQC/chain_film.py

echo "=== done ==="

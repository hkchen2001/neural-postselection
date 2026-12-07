#!/bin/bash
# 20260922/MBQC -- the nine sub-24 h cells of the chain ladder for ONE arm (COND)
# of the 20260922 gates (ro = p label, init 20260828), packed into one 24 h mig
# job, cheapest first.  20260919's packed slurm with the checkpoint, run dir,
# proof and driver moved to 20260922; 20260919's packed jobs ran the same nine
# cells in ~14 h.
#
#   COND=film sbatch -J mbqcro_film_packed 20260922/MBQC/postselect_chain_film_packed.slurm
#   COND=head sbatch -J mbqcro_head_packed 20260922/MBQC/postselect_chain_film_packed.slurm
#SBATCH --job-name=mbqcro_packed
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

if [ -z "${COND:-}" ]; then echo "ERROR: set COND (film|head)" >&2; exit 1; fi
case "${COND}" in film|head) ;; *) echo "ERROR: COND must be film or head" >&2; exit 1 ;; esac
export COND

CELLS=(
  "5 0.025 2e6   16384"
  "5 0.02  3e6   16384"
  "7 0.025 6e6   16384"
  "5 0.01  2e7   16384"
  "9 0.025 1e7   4096"
  "7 0.02  1.5e7 16384"
  "5 0.005 1.5e8 16384"
  "9 0.02  3e7   4096"
  "7 0.01  1.5e8 16384"
)

export SEED="${SEED:-11}"
export OUT_DIR="${OUT_DIR:-${RUN_DIR}/eval}"
export ACCS="${ACCS:-1.0,0.8,0.6,0.5,0.4,0.2}"
export TIE_BREAK="${TIE_BREAK:-1}"
export N_CAL="${N_CAL:-2e5}"
export CHAIN_BATCH="${CHAIN_BATCH:-8192}"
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
T_START="$(date +%s)"
T_END=$((T_START + WALL_SEC - 300))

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
echo "packed cells=${#CELLS[@]} cond=${COND} seed=${SEED} accs=${ACCS} tie_break=${TIE_BREAK} wall=${WALL_SEC}s"
nvidia-smi || true

i=0
for cell in "${CELLS[@]}"; do
  i=$((i + 1))
  read -r D_ P_ NB_ B_ <<< "${cell}"
  export DISTANCE="${D_}" P="${P_}" N_BLOCKS_TOTAL="${NB_}" BATCH="${B_}"
  export CKPT="${SCRATCH}/20260922/models_film/d${DISTANCE}_${COND}.pt"
  _SLUG="$(printf '%s' "${P}" | sed 's/^0\.//')"
  export OUT="${OUT_DIR}/d${DISTANCE}_${COND}_chain_p${_SLUG}_s${SEED}.npz"
  NOW="$(date +%s)"
  export TIME_LIMIT_SEC=$((T_END - NOW))
  if [ "${TIME_LIMIT_SEC}" -le 600 ]; then
    echo "!!! cell ${i}/${#CELLS[@]} d=${DISTANCE} p=${P}: only ${TIME_LIMIT_SEC}s left, SKIPPED" >&2
    continue
  fi
  echo
  echo "################ cell ${i}/${#CELLS[@]}: d=${DISTANCE} cond=${COND} p=${P} blocks=${N_BLOCKS_TOTAL} batch=${BATCH} ################"
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed=$((NOW - T_START))s time_limit=${TIME_LIMIT_SEC}s ckpt=${CKPT}"
  echo "=== stitch identity proof (A=100% must reproduce stim) ==="
  N=100000 python 20260831/MBQC/test_stitch_identity.py
  echo "=== chain scorer proof for the p-conditioned gate (at the cell's own rate) ==="
  python 20260922/MBQC/smoke_chain_film.py
  echo "=== chain postselection (exact acceptance, gate bound to p=${P}) ==="
  python 20260922/MBQC/chain_film.py
  echo "cell ${i} done at $(date -u +%Y-%m-%dT%H:%M:%SZ), $(( $(date +%s) - NOW ))s"
done

echo
echo "=== done: $(( $(date +%s) - T_START ))s total ==="

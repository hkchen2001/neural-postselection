#!/bin/bash
# 20260910/MBQC -- the 20260907 MBQC chain ladder (ro = 0 gate, 20260903) re-run
# at EXACT per-block acceptance 100/80/60/50/40/20 %.
#
# Same driver, same circuit, same gate as 20260907 part 2.  Two things differ:
#   ACCS       adds the 50 % cut, which 20260907 only interpolated;
#   TIE_BREAK  randomized tie-break at the boundary logit level, so the measured
#              acceptance lands on the request instead of on a quantised logit
#              level (bf16 steps at d = 7, 9; intrinsic top-level saturation at
#              d = 5 for p <= 0.01, where a plain cut cannot go below ~0.56).
#
# One job = one (DISTANCE, P, SEED) cell.  SEED=11 everywhere (11-14 for the four
# d9/p=0.005 seeds) so no cell shares a block stream with 20260831 or 20260907.
#
# Submit (see readme.md):
#   DISTANCE=5 P=0.01 N_BLOCKS_TOTAL=2e7 sbatch -J mbqcx_d5_p01 --time=00:40:00 \
#       20260910/MBQC/postselect_chain_exact.slurm
#SBATCH --job-name=mbqc_chain_exact
#SBATCH --output=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260910/MBQC/logs/%x.txt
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
RUN_DIR="${SCRATCH}/20260910/MBQC"

if [ -z "${DISTANCE:-}" ]; then
  echo "ERROR: set DISTANCE, e.g.  DISTANCE=5 P=0.01 sbatch -J mbqcx_d5_p01 ..." >&2
  exit 1
fi

export DISTANCE
export P="${P:-0.01}"
export SEED="${SEED:-11}"
# The perfect-readout gate (20260903), as in 20260907 part 2.
export CKPT="${CKPT:-${SCRATCH}/20260903/models_st_pf_p025/d${DISTANCE}_st_attn.pt}"
export OUT_DIR="${OUT_DIR:-${RUN_DIR}/eval}"
_SLUG="$(printf '%s' "${P}" | sed 's/^0\.//')"
export OUT="${OUT:-${OUT_DIR}/d${DISTANCE}_chain_p${_SLUG}_s${SEED}.npz}"
# The two knobs this run exists for.
export ACCS="${ACCS:-1.0,0.8,0.6,0.5,0.4,0.2}"
export TIE_BREAK="${TIE_BREAK:-1}"
export BATCH="${BATCH:-16384}"
export N_CAL="${N_CAL:-2e5}"
export CHAIN_BATCH="${CHAIN_BATCH:-8192}"
# Effectively unbounded unless the submit line sizes it: the wall stops the run
# and a complete tally is written at whatever block count it reached.
export N_BLOCKS_TOTAL="${N_BLOCKS_TOTAL:-1e12}"
export MAX_CHAINS="${MAX_CHAINS:-1e12}"
export SAVE_EVERY_SEC="${SAVE_EVERY_SEC:-300}"

# Stop and write a complete tally five minutes before the wall would kill it,
# derived from the wall SLURM actually granted so a --time override needs no edit.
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
echo "distance=${DISTANCE} p=${P} seed=${SEED} blocks=${N_BLOCKS_TOTAL} accs=${ACCS} tie_break=${TIE_BREAK}"
echo "wall=${WALL_SEC}s time_limit=${TIME_LIMIT_SEC}s ckpt=${CKPT}"
nvidia-smi || true

# Two proofs gate the run.  The stitching proof is gate-independent; the scorer
# proof checks that THIS checkpoint, through the chain scorer path, gives bitwise
# the logits of its own training loader and that bulk blocks are in-distribution.
echo "=== stitch identity proof (A=100% must reproduce stim) ==="
N=100000 python 20260831/MBQC/test_stitch_identity.py
echo "=== chain scorer proof for the ro = 0 gate (at its training rate) ==="
# Checks 3/3b of this proof compare bulk blocks with the p = 0.025 TRAINING set, so
# it must run at P=0.025 whatever the cell's rate (2026-09-10: run at the cell's
# own P it fails every transfer cell and aborted jobs 13697993/94/92).
P=0.025 python 20260907/smoke_chain_pf.py

echo "=== chain postselection (exact acceptance) ==="
python 20260831/MBQC/postselect_chain.py

echo "=== done ==="

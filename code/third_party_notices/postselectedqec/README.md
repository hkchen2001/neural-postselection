# PostSelectedQEC

Simulates post-gap estimation for Knill-style quantum error correction on rotated surface codes
(RSC, XZZX, toric, and dumbbell cluster variants) using [Stim](https://github.com/quantumlib/Stim)
and [PyMatching](https://github.com/oscarhiggott/PyMatching), with SQLite data management and
Princeton Della/SLURM cluster support.

## Setup

```bash
# Activate the project virtual environment
source ~/.virtualenvs/psqec/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install the project in editable mode (required for imports to work)
pip install -e .
```

## Running an experiment locally

```bash
python run_gap.py <num_workers> <num_shots>
# Example:
python run_gap.py 4 100000
```

Results are saved to the SQLite database in `data/`.

## Running on Della (Princeton HPC)

```bash
# Submit a standard job
sbatch jobs/run_gap_cluster.sh

# Submit a smaller job
sbatch jobs/run_gap_cluster_small.sh

# After jobs complete, aggregate the output shards
sbatch jobs/database_aggregation.sh
```

## Project structure

```
src/
  gap_estimation.py       # PGEstimator — core post-gap computation
  stim_constructions/     # Stim circuit builders (RSC, XZZX, toric, dumbbell)
  utils/                  # Data layer (memory_utils.py), QEC utilities
  aggregate_database.py   # Post-run aggregation of Della SQLite shards
  generate_plots.py       # Standalone plotting script
run_gap.py                # Main experiment entry point
jobs/                     # SLURM job scripts
playground/               # Jupyter notebooks for analysis (see playground/v1/)
data/                     # SQLite databases (gitignored)
figures/                  # Output figures
tests/                    # pytest test suite
```

## Documentation

Agent-facing documentation lives in `.claude/docs/`. See `.claude/docs/doc_index.md` for an index.

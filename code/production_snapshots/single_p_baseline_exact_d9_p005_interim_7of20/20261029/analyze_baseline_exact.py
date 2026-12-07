"""Pool the production shards of the single-p noisy-readout baseline, report the
DIRECT 90-round memory logical error probability with 95 % Clopper-Pearson
intervals at every acceptance, set it beside the manuscript's mixed-p FiLM gate
(20260922, same chain, same acceptance rule), and write the fixed production
manifest + archive.

Rules enforced here, not left to the reader:
  * only files under eval/ are production; smoke/ is never pooled;
  * every pooled file must carry identical metadata except `seed`, a distinct
    seed, tie_break = true, the 20260828 checkpoint, and the six-point grid;
  * a shard is reported with its completion state (budget reached / stopped by
    the time limit / log missing or no `=== done`), nothing is relabelled;
  * no per-round or per-block conversion anywhere.

Usage (login node, neural_qec):
    python 20261029/analyze_baseline_exact.py            # report + manifest
    PACK=1 python 20261029/analyze_baseline_exact.py     # ... and the tar.gz
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path("/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation")
RUN = SCRATCH / "20261029/MBQC_baseline_exact"
EVAL, LOGS, SMOKE = RUN / "eval", RUN / "logs", RUN / "smoke"
# Dry-run overrides (used once to exercise this script on the smoke tally; the
# production read-out leaves both unset).  SEEDS="10001-10021" widens the pool.
if os.environ.get("EVAL_DIR"):
    EVAL = Path(os.environ["EVAL_DIR"])
    LOGS = EVAL
FILM_GLOB = str(SCRATCH / "20260922/MBQC/eval/d9_film_chain_p005_s*.npz")
FILM_CKPT = str(SCRATCH / "20260922/models_film/d9_film.pt")
BASE_CKPT = str(SCRATCH / "20260828/models_st_p025/d9_st_attn.pt")
LEGACY_GLOB = str(SCRATCH / "20260831/MBQC/eval/d9_chain_p005_s1.npz")
GRID = [1.0, 0.8, 0.6, 0.5, 0.4, 0.2]
BUDGET_TOTAL = int(float(os.environ.get("BUDGET_TOTAL", "1e10")))
BUDGET_SHARD = int(float(os.environ.get("BUDGET_SHARD", "5e8")))
_sr = os.environ.get("SEEDS", "10001-10020")
PROD_SEEDS = (set(range(int(_sr.split("-")[0]), int(_sr.split("-")[1]) + 1)) if "-" in _sr
              else {int(x) for x in _sr.split(",")})
OUT_DIR = Path(os.environ.get("OUT_DIR", str(REPO / "20261029")))
PACK = os.environ.get("PACK", "0") == "1"


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cp_interval(k: int, n: int, alpha=0.05):
    """Clopper-Pearson (exact binomial) two-sided 95 % interval."""
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def load(f):
    z = np.load(f)
    md = json.loads(str(z["metadata_json"]))
    return z, md


def pool(files, expect_ckpt, label):
    """Sum the count arrays over files after proving they are poolable."""
    metas, seeds, rows = {}, [], []
    acc = None
    tot = dict(n_blocks_seen=0, n_accepted=np.zeros(6, np.int64),
               n_chains=np.zeros(6, np.int64), n_wrong=np.zeros(6, np.int64))
    for f in files:
        z, md = load(f)
        assert md["checkpoint"] == expect_ckpt, (label, f, md["checkpoint"])
        assert md.get("tie_break") is True, (label, f, "tie_break not true")
        assert md.get("scorer", "nn") == "nn", (label, f)
        g = [float(x) for x in z["acceptance_grid"]]
        assert g == GRID, (label, f, g)
        assert md["seed"] not in seeds, (label, f, "duplicate seed")
        seeds.append(md["seed"])
        key = json.dumps({k: v for k, v in md.items() if k != "seed"}, sort_keys=True)
        metas.setdefault(key, []).append(os.path.basename(f))
        acc = g
        tot["n_blocks_seen"] += int(z["n_blocks_seen"])
        for k in ("n_accepted", "n_chains", "n_wrong"):
            tot[k] += z[k].astype(np.int64)
        rows.append(dict(file=f, seed=md["seed"], n_blocks_seen=int(z["n_blocks_seen"]),
                         n_accepted=z["n_accepted"].astype(np.int64).tolist(),
                         n_chains=z["n_chains"].astype(np.int64).tolist(),
                         n_wrong=z["n_wrong"].astype(np.int64).tolist(),
                         tau=[float(x) for x in z["tau"]],
                         tie_frac=[float(x) for x in z["tie_frac"]], sha256=sha256(f)))
    if len(metas) != 1:
        raise SystemExit(f"{label}: {len(metas)} distinct metadata variants -- refusing to pool:\n"
                         + "\n".join(f"  {v}" for v in metas.values()))
    return acc, tot, rows, json.loads(next(iter(metas)))


def table(acc, tot, rounds):
    out = []
    nb = tot["n_blocks_seen"]
    for i, a in enumerate(acc):
        n, k = int(tot["n_chains"][i]), int(tot["n_wrong"][i])
        lo, hi = cp_interval(k, n)
        out.append(dict(acceptance_nominal=a,
                        acceptance_measured=(int(tot["n_accepted"][i]) / nb if nb else float("nan")),
                        n_blocks_seen=nb, n_accepted=int(tot["n_accepted"][i]),
                        n_memories=n, n_failures=k,
                        p_fail=(k / n if n else float("nan")), ci95_lo=lo, ci95_hi=hi,
                        rounds=rounds))
    return out


def shard_state(row):
    """Completion state from the log and the counts; nothing is relabelled."""
    seed = row["seed"]
    logs = sorted(glob.glob(str(LOGS / "*.txt")) + glob.glob(str(LOGS / "*.log")))
    log = None
    for L in logs:
        try:
            txt = open(L, errors="replace").read()
        except OSError:
            continue
        if re.search(rf"\bseed={seed}\b", txt):
            log = (L, txt)
            break
    if log is None:
        return "NO LOG FOUND", None, None
    L, txt = log
    done = "=== done ===" in txt
    proofs = ("PROVENANCE PASSED" in txt, "ALL CHECKS PASSED" in txt or "all checks passed" in txt.lower())
    jobid = re.search(r"jobid=(\S+)", txt)
    if row["n_blocks_seen"] >= BUDGET_SHARD:
        st = "COMPLETE: block budget reached"
    elif done:
        st = f"COMPLETE TALLY, STOPPED BY TIME LIMIT at {row['n_blocks_seen']:,} blocks"
    else:
        st = f"IN PROGRESS / INTERRUPTED (checkpointed tally at {row['n_blocks_seen']:,} blocks, no '=== done')"
    return st, os.path.basename(L) + (f" job {jobid.group(1)}" if jobid else ""), proofs


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prod_files = sorted(glob.glob(str(EVAL / "d9_chain_p005_s*.npz")))
    prod_files = [f for f in prod_files if int(re.search(r"_s(\d+)\.npz$", f).group(1)) in PROD_SEEDS]
    if not prod_files:
        raise SystemExit(f"no production tallies under {EVAL}")
    acc, tot, rows, meta = pool(prod_files, BASE_CKPT, "baseline")
    rounds = meta["rounds"]
    assert rounds == 90 and meta["n_blocks_per_chain"] == 10 and meta["distance"] == 9
    assert meta["p"] == meta["q"] == meta["p_readout"] == 0.005
    base = table(acc, tot, rounds)

    film_files = sorted(glob.glob(FILM_GLOB))
    facc, ftot, frows, fmeta = pool(film_files, FILM_CKPT, "film")
    assert fmeta["rounds"] == rounds and fmeta["p"] == 0.005
    film = table(facc, ftot, rounds)

    # legacy 20260831 seed-1 tally, for the record only (plain quantile, 5-point grid)
    legacy = None
    if os.path.exists(LEGACY_GLOB):
        z, md = load(LEGACY_GLOB)
        nb = int(z["n_blocks_seen"])
        legacy = [dict(acceptance_nominal=float(a), acceptance_measured=int(x) / nb,
                       n_memories=int(c), n_failures=int(w), p_fail=int(w) / int(c))
                  for a, x, c, w in zip(z["acceptance_grid"], z["n_accepted"], z["n_chains"], z["n_wrong"])]

    # ---- report --------------------------------------------------------------
    states = [shard_state(r) for r in rows]
    budget_used = tot["n_blocks_seen"]
    lines = []
    P = lines.append
    P(f"# 20261029 MBQC_baseline_exact -- report ({t0})\n")
    P("Single-p noisy-readout baseline `20260828/models_st_p025/d9_st_attn.pt` "
      f"(sha256 {sha256(BASE_CKPT)[:16]}...) on the 10-block, {rounds}-round chain at "
      "p = q = p_readout = 0.005, exact acceptance with randomized tie-break.\n")
    P(f"Production shards pooled: {len(rows)} (seeds {min(r['seed'] for r in rows)}-"
      f"{max(r['seed'] for r in rows)}), proposed blocks {budget_used:,} of the fixed "
      f"budget {BUDGET_TOTAL:,} ({100 * budget_used / BUDGET_TOTAL:.1f} %).\n")
    P("## Shards\n")
    P("| seed | blocks seen | state | log | proofs (provenance, identity) |")
    P("|---|---|---|---|---|")
    for r, (st, L, pr) in zip(rows, states):
        P(f"| {r['seed']} | {r['n_blocks_seen']:,} | {st} | {L or '-'} | {pr if pr else '-'} |")
    P("")

    def block(title, tb, chk):
        P(f"## {title}\n")
        P(f"checkpoint `{chk}`\n")
        P("| A nominal | A measured | proposed blocks | accepted blocks | completed 90-round memories | failures | P(fail), direct | 95 % CI (Clopper-Pearson) |")
        P("|---|---|---|---|---|---|---|---|")
        for r in tb:
            P(f"| {r['acceptance_nominal']:.1f} | {r['acceptance_measured']:.4f} | {r['n_blocks_seen']:,} | "
              f"{r['n_accepted']:,} | {r['n_memories']:,} | {r['n_failures']:,} | {r['p_fail']:.3e} | "
              f"[{r['ci95_lo']:.3e}, {r['ci95_hi']:.3e}] |")
        P("")

    block("Baseline (this run)", base, BASE_CKPT)
    block(f"Mixed-p FiLM gate (manuscript data, {len(frows)} seeds "
          f"{min(r['seed'] for r in frows)}-{max(r['seed'] for r in frows)}, untouched)", film, FILM_CKPT)
    P("## Side by side (direct 90-round failure probability; both at measured acceptance)\n")
    P("| A nominal | baseline A meas | baseline P(fail) [CI] | FiLM A meas | FiLM P(fail) [CI] | ratio baseline/FiLM |")
    P("|---|---|---|---|---|---|")
    for b, f in zip(base, film):
        # ratio only when both gates have at least one failure; otherwise 'n/a'
        ratio = (f"{b['p_fail'] / f['p_fail']:.2f}"
                 if (b["n_failures"] > 0 and f["p_fail"] > 0) else "n/a")
        P(f"| {b['acceptance_nominal']:.1f} | {b['acceptance_measured']:.4f} | {b['p_fail']:.3e} "
          f"[{b['ci95_lo']:.2e}, {b['ci95_hi']:.2e}] | {f['acceptance_measured']:.4f} | {f['p_fail']:.3e} "
          f"[{f['ci95_lo']:.2e}, {f['ci95_hi']:.2e}] | {ratio} |")
    P("")
    P("The two gates differ in architecture head (FiLM conditioning), in the training "
      "collection (mixed-p, ro = p labels, fine-tuned from this baseline) and in training "
      "budget; a ratio here is a comparison of the two deployed postselectors, not an "
      "attribution to mixed-p training alone. Intervals are per-point exact binomial; "
      "acceptance points within one gate share blocks (nested sets) and are not independent.\n")
    if legacy:
        P("## For the record: the original 20260831 seed-1 tally (plain quantile, NOT pooled, NOT relabelled)\n")
        P("| A nominal | A measured | memories | failures | P(fail) |")
        P("|---|---|---|---|---|")
        for r in legacy:
            P(f"| {r['acceptance_nominal']:.1f} | {r['acceptance_measured']:.4f} | {r['n_memories']:,} | {r['n_failures']:,} | {r['p_fail']:.3e} |")
        P("")
    report = "\n".join(lines)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "REPORT_baseline_exact.md").write_text(report)
    print(report)

    # ---- machine-readable results + manifest -------------------------------------
    res = dict(generated=t0, rounds=rounds, grid=GRID, budget_total=BUDGET_TOTAL,
               budget_shard=BUDGET_SHARD, blocks_pooled=int(budget_used),
               baseline=dict(checkpoint=BASE_CKPT, checkpoint_sha256=sha256(BASE_CKPT),
                             metadata=meta, points=base, shards=rows,
                             shard_states=[dict(seed=r["seed"], state=s[0], log=s[1]) for r, s in zip(rows, states)]),
               film=dict(checkpoint=FILM_CKPT, checkpoint_sha256=sha256(FILM_CKPT),
                         metadata=fmeta, points=film, shards=frows),
               legacy_20260831_seed1=legacy)
    (OUT_DIR / "results_baseline_exact.json").write_text(json.dumps(res, indent=1))
    with open(OUT_DIR / "results_baseline_exact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gate", "acceptance_nominal", "acceptance_measured", "n_blocks_seen", "n_accepted",
                    "n_memories_90round", "n_failures", "p_fail", "ci95_lo", "ci95_hi"])
        for g, tb in (("baseline_20260828_single_p", base), ("film_20260922_mixed_p", film)):
            for r in tb:
                w.writerow([g, r["acceptance_nominal"], f"{r['acceptance_measured']:.6f}", r["n_blocks_seen"],
                            r["n_accepted"], r["n_memories"], r["n_failures"], f"{r['p_fail']:.6e}",
                            f"{r['ci95_lo']:.6e}", f"{r['ci95_hi']:.6e}"])

    # fixed production manifest: every file that enters the pool, with hashes
    man = [("baseline production tally", r["file"], r["sha256"]) for r in rows]
    man += [("baseline provenance json", p, sha256(p)) for p in sorted(glob.glob(str(EVAL / "*.provenance.json")))]
    man += [("baseline job log", p, sha256(p)) for p in sorted(glob.glob(str(LOGS / "*.txt")))]
    man += [("film manuscript tally (untouched)", r["file"], r["sha256"]) for r in frows]
    man += [("checkpoint", BASE_CKPT, sha256(BASE_CKPT)), ("checkpoint (film)", FILM_CKPT, sha256(FILM_CKPT))]
    for rel in ("20260831/MBQC/postselect_chain.py", "20260831/MBQC/chain_stitch.py",
                "20260831/MBQC/chain_windows.py", "20260831/MBQC/test_stitch_identity.py",
                "20260831/MBQC/test_window_identity.py", "20261029/run_shard.sh",
                "20261029/postselect_chain_baseline_exact.slurm", "20261029/check_provenance.py",
                "20261029/analyze_baseline_exact.py"):
        man.append(("code", str(REPO / rel), sha256(REPO / rel)))
    try:
        git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        git = "?"
    with open(OUT_DIR / "MANIFEST_baseline_exact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["role", "path", "sha256"])
        w.writerows(man)
        w.writerow(["git HEAD (date dirs are gitignored; code hashes above are authoritative)", git, ""])
    print(f"\nwrote {OUT_DIR}/REPORT_baseline_exact.md, results_baseline_exact.{{json,csv}}, MANIFEST_baseline_exact.csv")

    if PACK:
        name = "single_p_baseline_exact_d9_p005"
        # archive lands at the repo root for production; a dry run with OUT_DIR set
        # keeps it next to its report instead of polluting the repo.
        tar_path = (REPO if OUT_DIR == REPO / "20261029" else OUT_DIR) / f"{name}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            def add(p, arc):
                tf.add(p, arcname=f"{name}/{arc}")
            for r in rows:
                add(r["file"], "scratch/20261029/MBQC_baseline_exact/eval/" + os.path.basename(r["file"]))
            for p in sorted(glob.glob(str(EVAL / "*.provenance.json"))):
                add(p, "scratch/20261029/MBQC_baseline_exact/eval/" + os.path.basename(p))
            for p in sorted(glob.glob(str(LOGS / "*.txt"))):
                add(p, "scratch/20261029/MBQC_baseline_exact/logs/" + os.path.basename(p))
            for p in sorted(glob.glob(str(SMOKE / "*"))):
                add(p, "scratch/20261029/MBQC_baseline_exact/smoke/" + os.path.basename(p))
            for r in frows:
                add(r["file"], "scratch/20260922/MBQC/eval/" + os.path.basename(r["file"]))
            for rel in ("20261029/REPORT_baseline_exact.md", "20261029/results_baseline_exact.json",
                        "20261029/results_baseline_exact.csv", "20261029/MANIFEST_baseline_exact.csv",
                        "20261029/readme.md", "20261029/run_shard.sh",
                        "20261029/postselect_chain_baseline_exact.slurm", "20261029/check_provenance.py",
                        "20261029/analyze_baseline_exact.py", "20260831/MBQC/postselect_chain.py",
                        "20260831/MBQC/chain_stitch.py", "20260831/MBQC/chain_windows.py",
                        "20260831/MBQC/test_stitch_identity.py", "20260831/MBQC/test_window_identity.py"):
                if (REPO / rel).exists():
                    add(REPO / rel, "repo/" + rel)
        print(f"archive: {tar_path}  sha256 {sha256(tar_path)}")


if __name__ == "__main__":
    sys.exit(main())

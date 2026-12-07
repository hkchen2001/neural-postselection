"""Repeated-teleport LER: full-noise baseline vs perfect Bell prep (user 2026-08-02).

For the 20260720 setup (N = d Knill teleports, option-A noise
p_bell = q = p_idle = p, builder
``repeated_teleport_postsel.build_repeated_teleport_z_memory_records``
verbatim) this measures, per (d, p) cell:

  baseline : the circuit exactly as in 20260720 (q_ancilla = q default),
             MWPM on its own DEM — reproduces the pooled-run baselines.
  nobell   : p_bell = 0 AND q_ancilla = 0 (every Bell pair's DEPOLARIZE1 and
             both prep patches' visible stab-round ancilla flips removed).
             Everything else stays at p: the memory's P0 encoding round keeps
             q, all destructive readouts keep q, the memory keeps p_idle.
             Decoded twice per shot:
               nominal : the full-noise DEM (decoder fixed, as in every
                         postselection run — the perfect-postselection limit)
               matched : the nobell circuit's own DEM

Grid (env-overridable): p in {0.005, 0.01, 0.02} x d in {5, 7, 9}, N = d.
Adaptive shots per stream: chunks until n_wrong >= MIN_WRONG (both decoders
for nobell) with at least SHOTS_MIN, capped at SHOTS_MAX. Tally-only npz per
cell (atomic, resume skips finished cells). ``--verify`` runs the check suite.
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "teleportation"))

from repeated_teleport_postsel import (  # noqa: E402
    build_repeated_teleport_z_memory_records,
)


def env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def env_int(name: str, default: int) -> int:
    return int(float(env_str(name, str(default))))


def build_variant(distance: int, p: float, variant: str):
    kw = dict(distance=distance, n_teleport=distance, q=p, p_bell=p, p_idle=p)
    if variant == "nobell":
        kw["p_bell"] = 0.0
        kw["q_ancilla"] = 0.0
    elif variant != "baseline":
        raise ValueError(variant)
    circuit, _ = build_repeated_teleport_z_memory_records(**kw)
    return circuit


def run_cell(distance: int, p: float, seed: int, min_wrong: int,
             shots_min: int, shots_max: int, chunk: int) -> dict:
    import pymatching

    base = build_variant(distance, p, "baseline")
    nobell = build_variant(distance, p, "nobell")
    dem_nominal = base.detector_error_model(decompose_errors=True)
    m_nominal = pymatching.Matching(dem_nominal)
    m_matched = pymatching.Matching(nobell.detector_error_model(decompose_errors=True))

    out = {}
    streams = [
        ("baseline", base, [("baseline", m_nominal)]),
        ("nobell", nobell, [("nobell_nominal", m_nominal),
                            ("nobell_matched", m_matched)]),
    ]
    for sname, circuit, decoders in streams:
        conv = circuit.compile_m2d_converter()
        n_shots = 0
        n_err = {k: 0 for k, _ in decoders}
        part = 0
        t0 = time.time()
        while n_shots < shots_max and (
            n_shots < shots_min or min(n_err.values()) < min_wrong
        ):
            n = min(chunk, shots_max - n_shots)
            m = circuit.compile_sampler(seed=seed * 1_000_000 + part).sample(n)
            dets, obs = conv.convert(measurements=m, separate_observables=True)
            for k, matcher in decoders:
                pred = matcher.decode_batch(dets)[:, 0].astype(bool)
                n_err[k] += int((pred != obs[:, 0]).sum())
            n_shots += n
            part += 1
        rate = n_shots / max(time.time() - t0, 1e-9)
        out[f"{sname}_n_shots"] = n_shots
        for k, _ in decoders:
            out[f"{k}_n_errors"] = n_err[k]
            print(f"    {k:16s} LER={n_err[k] / n_shots:.6g}  "
                  f"({n_err[k]} / {n_shots}, {rate:7.0f} shots/s)", flush=True)
        seed += 500  # nobell stream draws fresh chunks
    return out


def atomic_save(output: Path, cell: dict, meta: dict) -> None:
    tmp = output.with_name(output.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
        **{k: np.int64(v) for k, v in cell.items()},
    )
    os.replace(tmp, output)


def main() -> None:
    dists = [int(x) for x in env_str("DISTANCES", "5,7,9").split(",")]
    p_list = [float(x) for x in env_str("P_LIST", "0.005,0.01,0.02").split(",")]
    seed = env_int("SEED", 1)
    min_wrong = env_int("MIN_WRONG", 200)
    shots_min = env_int("SHOTS_MIN", 1_000_000)
    shots_max = env_int("SHOTS_MAX", 30_000_000)

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    out_dir = Path(env_str("OUT_DIR", f"{bell_base}/20260802/nobell_baseline"))
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "circuit": "repeated_teleport_postsel.build_repeated_teleport_z_memory_records",
        "n_teleport": "d",
        "noise": "baseline: p_bell=q=p_idle=p (20260720); nobell: p_bell=0, "
                 "q_ancilla=0, q=p_idle=p (P0 encoding + readouts keep q)",
        "decoders": "nominal = full-noise DEM; matched = nobell circuit's own DEM",
        "seed": seed,
        "min_wrong": min_wrong,
        "shots_min": shots_min,
        "shots_max": shots_max,
    }

    t0 = time.time()
    for d in dists:
        for i, p in enumerate(p_list):
            ptag = f"{p:g}".replace("0.", "0p")
            output = out_dir / f"d{d}_N{d}_p{ptag}_nobell_baseline.npz"
            if output.exists():
                print(f"[skip] d={d} p={p:g}: {output.name} exists", flush=True)
                continue
            print(f"[cell] d={d} N={d} p={p:g}", flush=True)
            chunk = 100_000 if d < 9 else 50_000
            cell = run_cell(d, p, seed + 10_000 * d + 100 * i,
                            min_wrong, shots_min, shots_max, chunk)
            atomic_save(output, cell, {**meta, "distance": d, "p": p})
    print(f"DONE  wall {time.time() - t0:.0f}s  -> {out_dir}", flush=True)


def _verify() -> None:
    """`[[feedback-qec-verify-p0-injection]]` checks."""
    import pymatching

    print("[verify 1] p=0: both variants deterministic, LER=0 (d=3)")
    for variant in ("baseline", "nobell"):
        c = build_variant(3, 0.0, variant)
        c.detector_error_model(allow_gauge_detectors=False)
        m = pymatching.Matching(c.detector_error_model(decompose_errors=True))
        s = c.compile_sampler(seed=3).sample(2000)
        dets, obs = c.compile_m2d_converter().convert(
            measurements=s, separate_observables=True)
        pred = m.decode_batch(dets)[:, 0].astype(bool)
        assert dets.sum() == 0 and (pred == obs[:, 0]).all()
    print("  ok")

    print("[verify 2] baseline circuit == the 20260720 driver's circuit (text)")
    for d, p in ((3, 0.02), (5, 0.013)):
        a = build_variant(d, p, "baseline")
        b, _ = build_repeated_teleport_z_memory_records(
            distance=d, n_teleport=d, q=p, p_bell=p, p_idle=p)
        assert str(a) == str(b), f"d={d} mismatch"
    print("  ok")

    print("[verify 3] nobell noise accounting (d=3, N=3, p=0.02): no "
          "DEPOLARIZE1 on Bell patches, P0/readout q intact")
    p = 0.02
    base, nb = build_variant(3, p, "baseline"), build_variant(3, p, "nobell")

    def count_targets(c, prefix: str) -> int:
        return sum(len(ln.split()) - 1 for ln in str(c).splitlines()
                   if ln.startswith(prefix))

    ndat, nchk, N = 9, 8, 3
    dep_b = count_targets(base, f"DEPOLARIZE1({p})")
    dep_n = count_targets(nb, f"DEPOLARIZE1({p})")
    # baseline: idle (P0 pre-encode + one per interval) + bell (N pairs);
    # nobell removes exactly the N Bell layers
    assert dep_b - dep_n == N * ndat, (dep_b, dep_n)
    assert dep_n == (N + 1) * ndat
    # ancilla flips: baseline has (2N+1) noisy stab rounds, nobell only P0's
    xq_b = count_targets(base, f"X_ERROR({p})")
    xq_n = count_targets(nb, f"X_ERROR({p})")
    assert xq_b - xq_n == 2 * N * nchk, (xq_b, xq_n)
    # destructive-readout flips identical: q X_ERROR before every M line and
    # q Z_ERROR before every MX line, same counts in both variants
    assert count_targets(base, f"Z_ERROR({p})") == count_targets(nb, f"Z_ERROR({p})")
    print("  ok")

    print("[verify 4] nobell leak check: visible-layer detectors never fire "
          "(d=3, N=3, p=0.03, 4000 shots)")
    nb = build_variant(3, 0.03, "nobell")
    dets = nb.compile_detector_sampler(seed=7).sample(4000)
    coords = nb.get_detector_coordinates()
    vis_t = {4 * r - 3 for r in range(1, 4)}  # t = 4r-3, r = 1..N
    vis = [i for i, (_, _, t) in coords.items() if t in vis_t]
    assert len(vis) == 3 * 4  # N rounds x (d^2-1)/2 Z-checks
    assert dets[:, vis].sum() == 0
    assert dets.sum() > 0  # the rest of the circuit is noisy
    base_dets = build_variant(3, 0.03, "baseline").compile_detector_sampler(
        seed=7).sample(4000)
    assert base_dets[:, vis].sum() > 0  # baseline visible layers do fire
    print("  ok")

    print("[verify 5] injected X on P_2 data in nobell stream: the NOMINAL "
          "(full-noise) decoder absorbs it")
    kw = dict(distance=3, n_teleport=3, q=0.002, p_bell=0.0,
              p_idle=0.002, q_ancilla=0.0)
    clean, _ = build_repeated_teleport_z_memory_records(**kw)
    inj, _ = build_repeated_teleport_z_memory_records(
        **kw, inject=[("data_x", 2, 4)])
    # the injection IS prep-local noise, so the matched (nobell) DEM has no
    # edges for the visible detectors it fires — only the nominal decoder,
    # the one used for the nobell_nominal stream, can be probed this way
    m = pymatching.Matching(build_variant(3, 0.002, "baseline")
                            .detector_error_model(decompose_errors=True))
    ler = []
    for c in (clean, inj):
        s = c.compile_sampler(seed=11).sample(50_000)
        dets, obs = c.compile_m2d_converter().convert(
            measurements=s, separate_observables=True)
        pred = m.decode_batch(dets)[:, 0].astype(bool)
        ler.append(float((pred != obs[:, 0]).mean()))
    print(f"  clean LER={ler[0]:.5f}  injected LER={ler[1]:.5f}")
    assert abs(ler[1] - ler[0]) < 5 * max(np.sqrt(max(ler[0], 1e-5) / 50_000), 1e-4)
    print("  ok")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    if "--verify" in sys.argv[1:]:
        _verify()
    else:
        main()

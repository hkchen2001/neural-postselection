"""Pooled two-stage postselected teleportation: production driver.

One job = one (DISTANCE, N_TELEPORT) point. Runs a sequence of STREAMS --
baseline (accept-all) plus each GATE x TARGET per-pair acceptance -- through
the two-stage pipeline of teleportation/pooled_teleport_postsel.py:

  stage 1: classical pair-noise sampling, gate-scored on the visible layer,
           accepted at the calibrated per-pair threshold (cost 1/target,
           NEVER target^-N -- this is the point of the pooled version);
  stage 2: rest-circuit detector shots XOR probed pattern responses,
           decoded by the nominal full-noise MWPM matcher.

Unlike run_postsel_teleport.py (one-pass rejection; per-shot scores stored,
thresholds post-hoc), acceptance is baked in at generation here, so each
(gate, target) is its own stream; only tallies are stored. Per-stream chunked
progress with atomic saves + resume (completed streams are skipped, partial
streams continue at their chunk index; all seeds derive from SEED/stream/chunk).

Thresholds: NN gate accepts logit >= tau; count gate accepts jittered count
<= tau (uniform jitter = randomized tie-break, 20260713 convention). tau from
CAL_PATTERNS calibration samples at fixed seed.

Config via env vars (see the SLURM script / readme).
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
    load_online_gate,
    nn_scores,
)
from pooled_teleport_postsel import (  # noqa: E402
    build_rest_circuit,
    pattern_dets_obs,
    pattern_parities,
    probe_responses,
    sample_patterns,
    select,
)

SAVE_EVERY_SECONDS = 300.0


def env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def env_int(name: str, default: int) -> int:
    return int(env_str(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(env_str(name, str(default)))


def atomic_save(output: Path, state: dict, meta: dict) -> None:
    tmp = output.with_name(output.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        state_json=np.array(json.dumps(state, sort_keys=True)),
        metadata_json=np.array(json.dumps(meta, sort_keys=True)),
    )
    os.replace(tmp, output)


def score_patterns(pats, resp, gate, model, device, nn_batch, rng):
    """Per-pattern acceptance score, higher = cleaner.

    Both gates get a randomized tie-break: the count gate via uniform jitter
    on the integer count, the NN gate via a tiny (1e-6) jitter on the logit --
    at low p a large fraction of patterns shares the clean-syndrome logit atom
    exactly, and without a tie-break the quantile threshold could not realize
    acceptance targets inside that spike (20260713/20260718 delta-spike issue).
    """
    par = pattern_parities(pats, resp)
    if gate == "count":
        c = par.sum(axis=1).astype(np.float64)
        return -(c + rng.random(c.shape))
    logit = nn_scores(par[:, None, :], resp_prep_stub(resp), model, device,
                      batch_size=nn_batch)[:, 0].astype(np.float64)
    return logit + rng.random(logit.shape) * 1e-6


class resp_prep_stub:
    """Adapter: nn_scores only needs cell_y/cell_x/grid_size from PrepRecords."""

    def __init__(self, resp):
        self.cell_y = resp._cell_y
        self.cell_x = resp._cell_x
        self.grid_size = resp._grid_size


def main() -> None:
    distance = env_int("DISTANCE", 0)
    if distance <= 0:
        sys.stderr.write("ERROR: set DISTANCE env var\n")
        sys.exit(1)
    n_teleport = env_int("N_TELEPORT", distance)
    p_all = env_float("P", 0.025)  # sets all three channels unless overridden
    p_bell = env_float("P_BELL", p_all)
    q = env_float("Q", p_all)
    p_idle = env_float("P_IDLE", p_all)
    # adaptive shots: run to SHOTS_MIN, then stop once MIN_WRONG wrong events
    # are banked, else continue to SHOTS_MAX
    shots_min = env_int("SHOTS_MIN", 10_000_000)
    shots_max = env_int("SHOTS_MAX", 100_000_000)
    min_wrong = env_int("MIN_WRONG", 100)
    chunk = env_int("CHUNK", 100_000)
    seed = env_int("SEED", 1)
    nn_batch = env_int("BATCH_SIZE", 32768)
    cal_patterns = env_int("CAL_PATTERNS", 500_000)
    time_limit = env_float("TIME_LIMIT_SEC", 82800.0)
    targets = [float(t) for t in env_str("TARGETS", "0.9,0.7,0.5").split(",")]
    gates = env_str("GATES", "nn,count").split(",")

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    ckpt = Path(env_str(
        "CKPT", f"{bell_base}/20260703/online_models/d{distance}_bell_online.pt",
    ))
    out_dir = Path(env_str("OUT_DIR", f"{bell_base}/20260720/results_pooled"))
    p_tag = f"p{p_bell:g}".replace("0.", "0p")
    output = Path(env_str(
        "OUTPUT",
        str(out_dir / f"d{distance}_N{n_teleport}_{p_tag}_pooled_teleport.npz"),
    ))
    output.parent.mkdir(parents=True, exist_ok=True)

    def stream_done(st: dict) -> bool:
        return st["n_shots"] >= shots_max or (
            st["n_shots"] >= shots_min and st["n_wrong"] >= min_wrong
        )

    import pymatching
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 64, flush=True)
    print(f"pooled two-stage postselected teleportation  d={distance} N={n_teleport}", flush=True)
    print(f"  p_bell={p_bell} q={q} p_idle={p_idle}", flush=True)
    print(f"  shots {shots_min}..{shots_max}/stream (stop at {min_wrong} wrong)", flush=True)
    print(f"  gates={gates} targets={targets} (+ baseline)  device={device}", flush=True)
    print(f"  output={output}", flush=True)
    print("=" * 64, flush=True)

    t0 = time.time()
    resp_cache = Path(env_str(
        "RESP_CACHE", str(out_dir / f"resp_d{distance}_N{n_teleport}.npz"),
    ))
    _, prep = build_repeated_teleport_z_memory_records(
        distance=distance, n_teleport=n_teleport
    )
    if resp_cache.exists():
        from pooled_teleport_postsel import Responses  # noqa: PLC0415

        with np.load(resp_cache, allow_pickle=False) as z:
            resp = Responses(**{
                k: (int(z[k]) if z[k].ndim == 0 else np.array(z[k]))
                for k in z.files
            })
        print(f"[probe] loaded cached responses from {resp_cache}", flush=True)
    else:
        print("[probe] measuring pair-local error responses ...", flush=True)
        resp, _ = probe_responses(distance, n_teleport)
        tmp = resp_cache.with_name(resp_cache.stem + ".tmp.npz")
        np.savez_compressed(tmp, **vars(resp))
        os.replace(tmp, resp_cache)
        print(f"[probe] done in {time.time() - t0:.0f}s "
              f"(ndat={resp.n_data} nchk={resp.n_checks} ndet={resp.n_det}); "
              f"cached -> {resp_cache}", flush=True)
    resp._cell_y = prep.cell_y
    resp._cell_x = prep.cell_x
    resp._grid_size = prep.grid_size

    full, _ = build_repeated_teleport_z_memory_records(
        distance=distance, n_teleport=n_teleport,
        q=q, p_bell=p_bell, p_idle=p_idle,
    )
    matcher = pymatching.Matching(full.detector_error_model(decompose_errors=True))
    rest = build_rest_circuit(distance=distance, n_teleport=n_teleport, q=q, p_idle=p_idle)

    model = None
    ckpt_meta = {}
    if "nn" in gates:
        model, ckpt_meta = load_online_gate(ckpt, device)

    # threshold calibration (per gate, all targets) on a fixed pattern sample
    cal_rng = np.random.default_rng((seed, 999))
    cal = sample_patterns(
        cal_patterns, n_data=resp.n_data, n_checks=resp.n_checks,
        p_bell=p_bell, q_anc=q, rng=cal_rng,
    )
    taus: dict[str, dict[float, float]] = {}
    for g in gates:
        s = score_patterns(cal, resp, g, model, device, nn_batch,
                           np.random.default_rng((seed, 998)))
        taus[g] = {t: float(np.quantile(s, 1.0 - t)) for t in targets}
        print(f"[calibrate] {g}: " + "  ".join(f"{t:.0%}->tau={taus[g][t]:.4g}" for t in targets), flush=True)

    streams = [("baseline", 1.0)] + [(g, t) for g in gates for t in targets]
    state: dict[str, dict] = {}
    if output.exists():
        with np.load(output, allow_pickle=False) as z:
            state = json.loads(str(z["state_json"]))
        print(f"[resume] loaded state for {len(state)} streams", flush=True)

    meta = {
        "distance": distance, "n_teleport": n_teleport,
        "p_bell": p_bell, "q": q, "p_idle": p_idle,
        "seed": seed, "shots_min": shots_min, "shots_max": shots_max,
        "min_wrong": min_wrong,
        "checkpoint": str(ckpt) if "nn" in gates else None,
        "ckpt_epoch": int(ckpt_meta.get("epoch", -1)),
        "taus": {g: {str(t): v for t, v in d_.items()} for g, d_ in taus.items()},
        "method": "pooled two-stage (classical pair-noise sampling + probed XOR responses); decoder = nominal-noise DEM",
    }

    def save():
        atomic_save(output, state, meta)

    t_save = time.time()
    for s_idx, (gate, target) in enumerate(streams):
        key = f"{gate}:{target:g}"
        st = state.setdefault(
            key, {"n_shots": 0, "n_wrong": 0, "chunk_idx": 0,
                  "n_pat_sampled": 0, "n_pat_accepted": 0},
        )
        if stream_done(st):
            print(f"[{key}] complete ({st['n_shots']} shots, {st['n_wrong']} wrong), skipping", flush=True)
            continue
        while not stream_done(st):
            if time.time() - t0 > time_limit - 120:
                print(f"[time] budget reached in stream {key}; saving and exiting", flush=True)
                save()
                return
            n = min(chunk, shots_max - st["n_shots"])
            ci = st["chunk_idx"]
            dets, obs = rest.compile_detector_sampler(
                seed=seed * 1_000_000 + s_idx * 10_000 + ci
            ).sample(n, separate_observables=True)
            dets = dets.copy()
            obs = obs[:, 0].copy()
            for r in range(1, n_teleport + 1):
                rng = np.random.default_rng((seed, s_idx, ci, r))
                if gate == "baseline":
                    pats = sample_patterns(
                        n, n_data=resp.n_data, n_checks=resp.n_checks,
                        p_bell=p_bell, q_anc=q, rng=rng,
                    )
                    st["n_pat_sampled"] += n
                    st["n_pat_accepted"] += n
                else:
                    got, n_have = [], 0
                    tau = taus[gate][target]
                    draw = int(n / max(target, 0.05) * 1.1) + 1024
                    while n_have < n:
                        pats = sample_patterns(
                            draw, n_data=resp.n_data, n_checks=resp.n_checks,
                            p_bell=p_bell, q_anc=q, rng=rng,
                        )
                        sc = score_patterns(pats, resp, gate, model, device, nn_batch, rng)
                        ok = select(pats, sc >= tau)
                        got.append(ok)
                        st["n_pat_sampled"] += draw
                        st["n_pat_accepted"] += int(ok.has_x.shape[0])
                        n_have += ok.has_x.shape[0]
                    from pooled_teleport_postsel import concat  # noqa: PLC0415

                    pats = select(concat(got), np.arange(n_have) < n)
                pd, po = pattern_dets_obs(pats, resp, r)
                dets ^= pd
                obs ^= po
            pred = matcher.decode_batch(dets)[:, 0].astype(bool)
            st["n_wrong"] += int((pred != obs).sum())
            st["n_shots"] += n
            st["chunk_idx"] += 1
            el = time.time() - t0
            acc = st["n_pat_accepted"] / max(st["n_pat_sampled"], 1)
            print(
                f"[{key}] shots={st['n_shots']:>9d}  LER={st['n_wrong'] / st['n_shots']:.5g}  "
                f"stage1_acc={acc:.4f}  elapsed={el:6.0f}s",
                flush=True,
            )
            if time.time() - t_save >= SAVE_EVERY_SECONDS:
                save()
                t_save = time.time()

    save()
    print("\n=== final summary ===", flush=True)
    base = state.get("baseline:1", state.get("baseline:1.0", {}))
    base_ler = base.get("n_wrong", 0) / max(base.get("n_shots", 1), 1)
    print(f"baseline LER = {base_ler:.5g}  ({base.get('n_shots', 0)} shots)", flush=True)
    for gate, target in streams[1:]:
        st = state[f"{gate}:{target:g}"]
        ler = st["n_wrong"] / max(st["n_shots"], 1)
        red = base_ler / ler if ler > 0 else float("inf")
        acc = st["n_pat_accepted"] / max(st["n_pat_sampled"], 1)
        print(
            f"{gate:>6s} target={target:.0%}  achieved/pair={acc:.4f}  "
            f"kept LER={ler:.5g}  reduction={red:.2f}x  n_wrong={st['n_wrong']}",
            flush=True,
        )
    print(f"DONE  wall {time.time() - t0:.0f}s  -> {output}", flush=True)


if __name__ == "__main__":
    main()

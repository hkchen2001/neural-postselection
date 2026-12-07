"""Correctness checks for the bell3d detector circuit (run before trusting data).

Per the project's QEC-verification convention (zero-noise triviality + explicit
single-error injection, plus a cross-check against the already-proven 2D
sampler), this script exercises:

  1. p = 0 determinism: no detector fires, no observable flips.
  2. Single-error injection: an X (Z) on a patch-B data qubit right after the
     first transversal CNOT fires ONLY round-1 joint detectors at the adjacent
     Z-check (X-check) coordinates; an X on a syndrome ancilla right before its
     round-r MR (== a measurement flip at (c, r)) fires exactly the two
     time-adjacent detectors at c.
  3. Record-layout consistency: detection events recomputed by hand from the
     raw measurement record (via the documented block layout) match Stim's
     measurements-to-detections converter bit-for-bit, and the m2d observables
     match the gamma-chain parities.
  4. rounds = 1 cross-check vs standard_bell.sample_offline_shot: logical
     discrepancy rates and measured/readout syndrome firing rates agree within
     sampling error (the 2D path uses a completely independent
     TableauSimulator implementation).
  5. MWPM sanity at p_bell = q = 0.025: agree rate improves with distance.

Exit code 0 iff every check passes.

Usage:  python logical_bell_stim/bell3d/verify_circuit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bell3d.circuit import build_bell3d, build_matching  # noqa: E402
from standard_bell import sample_offline_shot  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILURES.append(name)


def detector_coords(bell) -> np.ndarray:
    """(num_detectors, 3) array of (x, y, t) from the circuit annotations."""

    coords = bell.circuit.get_detector_coordinates()
    return np.array([coords[i][:3] for i in range(bell.circuit.num_detectors)])


def fired_after_injection(bell, inject_line: str, anchor: str) -> np.ndarray:
    """Detector events of the p=0 circuit with one probability-1 error inserted.

    The injection must be a NOISE channel (X_ERROR(1) / Z_ERROR(1)), not a
    plain Pauli gate: a deterministic gate is absorbed into Stim's noiseless
    reference sample and produces no detection events.
    """

    lines = str(bell.circuit).splitlines()
    idx = next(i for i, line in enumerate(lines) if line.startswith(anchor))
    lines.insert(idx + 1, inject_line)
    circuit = stim.Circuit("\n".join(lines) + "\n")
    dets = circuit.compile_detector_sampler(seed=0).sample(1)[0]
    return dets


def main() -> int:
    # -- 1. zero-noise determinism ------------------------------------------
    for d in (3, 5):
        bell = build_bell3d(distance=d, q=0.0, p_bell=0.0)
        dets, obs = bell.circuit.compile_detector_sampler(seed=1).sample(
            500, separate_observables=True,
        )
        check(
            f"d={d} p=0: no detectors fire, no observable flips",
            not dets.any() and not obs.any(),
            f"n_det={bell.circuit.num_detectors}",
        )

    # -- 2. single-error injection ------------------------------------------
    d = 5
    bell = build_bell3d(distance=d, q=0.0, p_bell=0.0)
    coords = detector_coords(bell)
    offset = max(bell.layout.qubit_coords) + 1
    bulk_data = bell.layout.data_qubits[len(bell.layout.data_qubits) // 2]
    for pauli, expect_rounds in (("X", {1}), ("Z", {1})):
        fired = fired_after_injection(
            bell, f"{pauli}_ERROR(1) {bulk_data + offset}", anchor="CX ",
        )
        times = set(coords[fired][:, 2].astype(int))
        check(
            f"{pauli} on bulk B data qubit fires only round-1 joint detectors",
            fired.sum() in (1, 2) and times == expect_rounds,
            f"fired={int(fired.sum())} at t={sorted(times)}",
        )
    # mid-round data errors (the p_data mechanism): an X/Z on a bulk data qubit
    # of either patch right after round 2 must fire ONLY the two temporal
    # detectors at t=3 -- in particular nothing in the final layer (the
    # propagation through the second tCNOT cancels there by construction).
    lines_ref = str(bell.circuit).splitlines()
    mr_indices_ref = [i for i, line in enumerate(lines_ref) if line.startswith("MR ")]
    for patch, qubit_offset, mr_index in (("A", 0, 1), ("B", offset, bell.rounds + 1)):
        for pauli in ("X", "Z"):
            lines = list(lines_ref)
            lines.insert(
                mr_indices_ref[mr_index] + 1,
                f"{pauli}_ERROR(1) {bulk_data + qubit_offset}",
            )
            dets = (
                stim.Circuit("\n".join(lines) + "\n")
                .compile_detector_sampler(seed=0)
                .sample(1)[0]
            )
            times = set(coords[dets][:, 2].astype(int))
            check(
                f"{pauli} on bulk {patch} data after round 2 fires only t=3 detectors",
                int(dets.sum()) == 2 and times == {3},
                f"fired={int(dets.sum())} at t={sorted(times)}",
            )

    # structural: per-round noise sits only BETWEEN rounds -- the final
    # tCNOT + readout block is noiseless, so the circuit carries exactly
    # 1 (E_Bell) + 2*(rounds-1) DEPOLARIZE1 layers.
    noisy = build_bell3d(distance=5, q=0.025, p_bell=0.025, p_data=0.025)
    n_dep = sum(
        1 for line in str(noisy.circuit).splitlines() if line.startswith("DEPOLARIZE1")
    )
    check(
        "noise layers: E_Bell + one per inter-round gap, none before readout",
        n_dep == 1 + 2 * (noisy.rounds - 1),
        f"DEPOLARIZE1 lines={n_dep}, expect {1 + 2 * (noisy.rounds - 1)}",
    )

    # measurement flip: X on a syndrome ancilla right before a mid-round MR.
    ancilla = bell.layout.measurement_qubits[0]
    lines = str(bell.circuit).splitlines()
    mr_indices = [i for i, line in enumerate(lines) if line.startswith("MR ")]
    target_round = 3
    lines.insert(mr_indices[target_round - 1], f"X_ERROR(1) {ancilla}")
    dets = stim.Circuit("\n".join(lines) + "\n").compile_detector_sampler(seed=0).sample(1)[0]
    times = sorted(coords[dets][:, 2].astype(int))
    check(
        "measurement flip at round r fires the two time-adjacent detectors",
        int(dets.sum()) == 2 and times == [target_round, target_round + 1],
        f"fired={int(dets.sum())} at t={times}",
    )

    # -- 2b. final Bell measurement block is PERFECT ------------------------
    # structural: after the second transversal CNOT nothing but the two data
    # readouts (and detector/observable annotations) may appear -- no noise
    # instruction of any kind.
    noisy_lines = str(noisy.circuit).splitlines()
    last_cx = max(i for i, line in enumerate(noisy_lines) if line.startswith("CX "))
    tail_ops = {line.split("(")[0].split(" ")[0] for line in noisy_lines[last_cx + 1 :]}
    check(
        "no noise instructions after the second tCNOT (structural)",
        tail_ops <= {"MX", "M", "DETECTOR", "OBSERVABLE_INCLUDE", "TICK"},
        f"ops after final CX: {sorted(tail_ops)}",
    )
    # physical: with ONLY measurement noise (q=0.5, p_bell=p_data=0) no data
    # error ever exists, so a perfect readout must give an all-zero readout
    # syndrome and zero observable flips; any noise leaking into the final
    # block would break this immediately.
    qonly = build_bell3d(distance=5, q=0.5, p_bell=0.0, p_data=0.0)
    record_q = qonly.circuit.compile_sampler(seed=13).sample(20_000)
    _, _, ro_a_q, ro_b_q = qonly.split_record(record_q)
    ro_q = qonly.readout_syndrome(ro_a_q, ro_b_q)
    _, obs_q = qonly.circuit.compile_m2d_converter().convert(
        measurements=record_q, separate_observables=True,
    )
    check(
        "q=0.5 only: readout syndrome all-zero, observables never flip (perfect readout)",
        not ro_q.any() and not obs_q.any(),
        f"ro fired={int(ro_q.sum())} obs fired={int(obs_q.sum())} over 20k shots",
    )

    # -- 3. record layout vs Stim's m2d converter ---------------------------
    bell = build_bell3d(distance=5, q=0.025, p_bell=0.025, p_data=0.025)
    shots = 5000
    record = bell.circuit.compile_sampler(seed=7).sample(shots)
    dets_ref, obs_ref = bell.circuit.compile_m2d_converter().convert(
        measurements=record, separate_observables=True,
    )
    a_rounds, b_rounds, ro_a, ro_b = bell.split_record(record)
    ro_syn = bell.readout_syndrome(ro_a, ro_b).astype(bool)
    n = bell.n_checks
    manual = [a_rounds[:, 0] ^ b_rounds[:, 0]]
    for r in range(1, bell.rounds):
        manual.append(a_rounds[:, r] ^ a_rounds[:, r - 1])
        manual.append(b_rounds[:, r] ^ b_rounds[:, r - 1])
    is_x = np.array([q in set(bell.layout.x_check_qubits) for q in bell.layout.measurement_qubits])
    final_ro = np.where(is_x, ro_syn[:, :n], ro_syn[:, n:])
    manual.append(final_ro ^ a_rounds[:, -1] ^ b_rounds[:, -1])
    manual_dets = np.concatenate(manual, axis=1)
    check(
        "hand-computed detection events == Stim m2d converter",
        bool((manual_dets == dets_ref).all()),
    )
    data_index = {q: i for i, q in enumerate(bell.layout.data_qubits)}
    ell_z = np.bitwise_xor.reduce(
        ro_b[:, [data_index[q] for q in bell.layout.gamma_z_qubits]], axis=1,
    )
    ell_x = np.bitwise_xor.reduce(
        ro_a[:, [data_index[q] for q in bell.layout.gamma_x_qubits]], axis=1,
    )
    check(
        "hand-computed gamma-chain parities == m2d observables",
        bool((ell_z == obs_ref[:, 0]).all() and (ell_x == obs_ref[:, 1]).all()),
    )

    # -- 4. rounds=1 cross-check vs the 2D TableauSimulator path ------------
    d, p_bell, q = 3, 0.05, 0.02
    bell = build_bell3d(distance=d, rounds=1, q=q, p_bell=p_bell)
    shots3d = 200_000
    record = bell.circuit.compile_sampler(seed=11).sample(shots3d)
    _, obs = bell.circuit.compile_m2d_converter().convert(
        measurements=record, separate_observables=True,
    )
    a_rounds, b_rounds, ro_a, ro_b = bell.split_record(record)
    ro_rate_3d = bell.readout_syndrome(ro_a, ro_b).mean()
    rng = np.random.default_rng(5)
    shots2d = 2000
    ell = np.zeros((shots2d, 2))
    ro_rate_2d = 0.0
    for i in range(shots2d):
        shot = sample_offline_shot(
            distance=d, rounds=1, frame="I", p_bell=p_bell, q=q,
            readout_noise=False, p_ro=0.0, rng=rng, stim_seed=1000 + i,
        )
        ell[i] = (shot["ell_z"], shot["ell_x"])
        ro_rate_2d += float(np.mean(shot["readout_syndrome"])) / shots2d
    for k, name in enumerate(("ell_z", "ell_x")):
        r3, r2 = obs[:, k].mean(), ell[:, k].mean()
        sigma = np.sqrt(r2 * (1 - r2) / shots2d + r3 * (1 - r3) / shots3d)
        check(
            f"rounds=1 {name} rate matches 2D sampler",
            abs(r3 - r2) < 4 * sigma + 1e-9,
            f"3d={r3:.4f} 2d={r2:.4f} tol={4 * sigma:.4f}",
        )
    sigma = np.sqrt(ro_rate_2d * (1 - ro_rate_2d) / (shots2d * 2 * bell.n_checks))
    check(
        "rounds=1 readout-syndrome firing rate matches 2D sampler",
        abs(ro_rate_3d - ro_rate_2d) < 5 * sigma + 1e-9,
        f"3d={ro_rate_3d:.4f} 2d={ro_rate_2d:.4f}",
    )

    # -- 5. MWPM sanity: agree rate improves with d -------------------------
    # p_data engaged (phenomenological model, threshold ~3%): test safely
    # below threshold so 50k shots resolve the ordering.
    rates = []
    for d in (3, 5, 7):
        bell = build_bell3d(distance=d, q=0.015, p_bell=0.015, p_data=0.015)
        matching = build_matching(bell)
        dets, obs = bell.circuit.compile_detector_sampler(seed=2).sample(
            50_000, separate_observables=True,
        )
        pred = matching.decode_batch(dets)
        rates.append(float((np.asarray(pred, dtype=bool) == obs).all(axis=1).mean()))
    check(
        "MWPM agree rate improves with d at p_bell=q=p_data=0.015",
        rates[0] < rates[1] < rates[2],
        "agree(d=3,5,7)=" + ", ".join(f"{r:.4f}" for r in rates),
    )

    print(("ALL CHECKS PASSED" if not FAILURES else f"FAILED: {FAILURES}"), flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())

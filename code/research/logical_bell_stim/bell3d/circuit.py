"""Detector-complete multi-round (3D) logical-Bell circuit + MWPM decoding.

This is the 3D lift of ``standard_bell.build_bell_circuit``: the same two-patch
splice (patch A = rotated ``memory_x``, patch B = rotated ``memory_z``, ideal
transversal CNOT A->B after reset, ``DEPOLARIZE1(p_bell)`` on every patch-B
data qubit, ``rounds`` syndrome-extraction rounds with measurement flips ``q``,
a second ideal transversal CNOT, noiseless final data readout A->MX / B->M)
plus a phenomenological memory-noise term the 2D case has no room for:
``DEPOLARIZE1(p_data)`` on EVERY data qubit (both patches) after each
syndrome-measurement round EXCEPT the last -- the final Bell measurement block
(second tCNOT + data readout) is kept perfectly noiseless, so noise layers sit
only between consecutive rounds. Without p_data the rounds merely re-measure a
static error layer, measurement errors majority-vote away, and the MWPM
threshold is the ~15% code-capacity one; with p_data = p the model is the
standard phenomenological one (threshold ~3%). Assembled from FLATTENED
memory circuits and annotated with DETECTOR /
OBSERVABLE_INCLUDE instructions, so shots can be batch-sampled with Stim's
compiled sampler and decoded with PyMatching straight from the detector error
model. No neural network is involved anywhere: MWPM is the (offline) decoder.

Detector structure (discovered empirically at p=0 and verified by
``verify_circuit.py`` -- the first-round and final-layer detectors are JOINT
across the two patches because the patches form an entangled logical Bell
pair, so single-patch first-round checks are individually 50%-random):

    round 1:      A(c, 1) ^ B(c, 1)                  per check c, both bases
    rounds r>1:   P(c, r) ^ P(c, r-1)                per patch P, per check c
    final layer:  RO(c) ^ A(c, R) ^ B(c, R)          per check c

where RO(c) is the readout-derived stabilizer value of check c in its native
basis (patch A's X-checks from the A X-basis readout, patch B's Z-checks from
the B Z-basis readout).  Total detectors = 2 * rounds * n_checks.

Observables: OBSERVABLE_INCLUDE(0) = Stim's logical-Z chain on the patch-B
Z-readout (``ell_z``), OBSERVABLE_INCLUDE(1) = the logical-X chain on the
patch-A X-readout (``ell_x``) -- the same two parities the 2D generator stores
as ``logical_discrepancy`` (input frame fixed to I: a transversal Pauli frame
commutes with every stabilizer, so it changes neither the syndromes nor the
decoder-correctness label and is omitted from this pipeline).

Measurement record layout (``M = 2*rounds*n_checks + 2*n_data``):

    [A rounds (rounds, n_checks) | B rounds (rounds, n_checks)
     | A data readout MX (n_data) | B data readout M (n_data)]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_bell import (  # noqa: E402
    StimPatchLayout,
    _final_readout_supports_cached,
    build_rotated_memory,
    patch_layout,
)

_OFFSETTABLE_OPS = {"R", "RX", "H", "CX", "X", "Y", "Z", "MR", "M", "MX"}
_OFFSETTABLE_PREFIXES = ("X_ERROR(", "Y_ERROR(", "Z_ERROR(", "DEPOLARIZE")


def _patch_parts_flattened(circuit: stim.Circuit) -> tuple[list[str], list[str]]:
    """Reset block + measurement body of a memory circuit, REPEAT blocks unrolled.

    ``standard_bell._patch_circuit_parts`` operates on the un-flattened text, so
    for rounds > 1 it neither strips the DETECTOR lines inside REPEAT blocks nor
    lets the indented block contents be qubit-offset. Flattening first removes
    both hazards (for rounds = 1 the two extractions agree).
    """

    lines = [
        line
        for line in str(circuit.flattened()).splitlines()
        if not line.lstrip().startswith(
            ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"),
        )
    ]
    first_tick = next(i for i, line in enumerate(lines) if line == "TICK")
    resets = lines[:first_tick]
    body = lines[first_tick + 1 :]
    final_measure = max(i for i, line in enumerate(body) if line.startswith(("M ", "MX ")))
    del body[final_measure:]
    if final_measure > 0 and body[final_measure - 1].startswith(("X_ERROR(", "Z_ERROR(")):
        del body[final_measure - 1]
    return resets, body


def _offset_lines(lines: list[str], offset: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        op = line.split(" ", 1)[0]
        if op in _OFFSETTABLE_OPS or op.startswith(_OFFSETTABLE_PREFIXES):
            head, tail = line.split(" ", 1)
            out.append(head + " " + " ".join(str(int(t) + offset) for t in tail.split()))
        else:
            out.append(line)
    return out


def _insert_round_noise(
    body: list[str],
    p_data: float,
    data_qubits: list[int],
) -> list[str]:
    """DEPOLARIZE1(p_data) on the patch's data qubits after each MR round
    EXCEPT the last: the final Bell measurement block (second tCNOT + data
    readout) must stay perfectly noiseless, so noise sits only between
    consecutive rounds.

    Patch bodies are sequential in the circuit text but physically parallel
    (the patches do not interact between the two transversal CNOTs), so
    inserting per-patch after each patch's own MR line realizes 'data noise
    after each syndrome-measurement round' for the combined circuit.
    """

    if p_data <= 0.0:
        return body
    noise = f"DEPOLARIZE1({p_data}) " + " ".join(str(q) for q in data_qubits)
    last_mr = max(i for i, line in enumerate(body) if line.startswith("MR "))
    out: list[str] = []
    for i, line in enumerate(body):
        out.append(line)
        if line.startswith("MR ") and i != last_mr:
            out.append(noise)
    return out


def _support_matrix(
    layout: StimPatchLayout,
    supports: dict[int, tuple[int, ...]],
) -> np.ndarray:
    """(n_checks, n_data) bool matrix: readout syndrome = readout @ S.T mod 2."""

    matrix = np.zeros((layout.num_checks_per_round, layout.num_data_qubits), dtype=np.uint8)
    for i, check in enumerate(layout.measurement_qubits):
        if check in supports:
            matrix[i, list(supports[check])] = 1
    return matrix


@dataclass(frozen=True)
class Bell3DCircuit:
    """The annotated circuit plus everything needed to interpret its records."""

    distance: int
    rounds: int
    q: float
    p_bell: float
    p_data: float
    circuit: stim.Circuit
    layout: StimPatchLayout
    support_a: np.ndarray  # (n_checks, n_data) A X-checks from A X-readout
    support_b: np.ndarray  # (n_checks, n_data) B Z-checks from B Z-readout

    @property
    def n_checks(self) -> int:
        return self.layout.num_checks_per_round

    @property
    def n_data(self) -> int:
        return self.layout.num_data_qubits

    @property
    def num_measurements(self) -> int:
        return 2 * self.rounds * self.n_checks + 2 * self.n_data

    @property
    def record_bits(self) -> int:
        """Bits per stored raw record: syndrome volume + readout syndrome."""

        return (2 * self.rounds + 2) * self.n_checks

    def split_record(
        self,
        record: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(a_rounds, b_rounds, ro_a, ro_b) views of a (shots, M) sample array."""

        n, r = self.n_checks, self.rounds
        a_rounds = record[:, : r * n].reshape(-1, r, n)
        b_rounds = record[:, r * n : 2 * r * n].reshape(-1, r, n)
        ro_a = record[:, 2 * r * n : 2 * r * n + self.n_data]
        ro_b = record[:, 2 * r * n + self.n_data :]
        return a_rounds, b_rounds, ro_a, ro_b

    def readout_syndrome(self, ro_a: np.ndarray, ro_b: np.ndarray) -> np.ndarray:
        """Native-basis masked readout syndromes, 2D convention: (shots, 2*n_checks).

        Block A holds the X-check values (Z entries zero), block B the Z-check
        values (X entries zero), both in ``measurement_qubits`` order.
        """

        syn_a = (ro_a.astype(np.uint8) @ self.support_a.T) & 1
        syn_b = (ro_b.astype(np.uint8) @ self.support_b.T) & 1
        return np.concatenate([syn_a, syn_b], axis=1)

    def raw_records(self, record: np.ndarray) -> np.ndarray:
        """(shots, record_bits) uint8: [A rounds | B rounds | readout syndrome]."""

        a_rounds, b_rounds, ro_a, ro_b = self.split_record(record)
        return np.concatenate(
            [
                a_rounds.reshape(len(record), -1).astype(np.uint8),
                b_rounds.reshape(len(record), -1).astype(np.uint8),
                self.readout_syndrome(ro_a, ro_b),
            ],
            axis=1,
        )


def build_bell3d(
    *,
    distance: int,
    rounds: int | None = None,
    q: float,
    p_bell: float,
    p_data: float = 0.0,
) -> Bell3DCircuit:
    """Assemble the detector-annotated multi-round Bell circuit.

    ``p_data`` is the phenomenological per-round memory noise: DEPOLARIZE1 on
    every data qubit of both patches after each syndrome round except the last
    (the final tCNOT + readout block is perfectly noiseless).
    """

    if rounds is None:
        rounds = distance
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    for name, value in (("q", q), ("p_bell", p_bell), ("p_data", p_data)):
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be in [0, 1]")

    layout = patch_layout(distance=distance, rounds=rounds)
    a = build_rotated_memory(basis="x", distance=distance, rounds=rounds, q=q)
    b = build_rotated_memory(basis="z", distance=distance, rounds=rounds, q=q)
    a_resets, a_body = _patch_parts_flattened(a)
    b_resets, b_body = _patch_parts_flattened(b)
    offset = a.num_qubits
    a_data = list(layout.data_qubits)
    b_data = [qubit + offset for qubit in layout.data_qubits]
    a_body = _insert_round_noise(a_body, p_data, a_data)
    b_body = _insert_round_noise(b_body, p_data, [q_ - offset for q_ in b_data])
    cnot_targets: list[str] = []
    for qubit in layout.data_qubits:
        cnot_targets.extend([str(qubit), str(qubit + offset)])

    lines: list[str] = []
    lines.extend(a_resets)
    lines.extend(_offset_lines(b_resets, offset))
    lines.append("TICK")
    lines.append("CX " + " ".join(cnot_targets))
    if p_bell > 0.0:
        lines.append(f"DEPOLARIZE1({p_bell}) " + " ".join(str(qubit) for qubit in b_data))
    lines.append("TICK")
    lines.extend(a_body)
    lines.append("TICK")
    lines.extend(_offset_lines(b_body, offset))
    lines.append("TICK")
    lines.append("CX " + " ".join(cnot_targets))
    lines.append("MX " + " ".join(str(qubit) for qubit in a_data))
    lines.append("M " + " ".join(str(qubit) for qubit in b_data))

    n_checks = layout.num_checks_per_round
    n_data = len(a_data)
    total = 2 * rounds * n_checks + 2 * n_data
    check_qubits = list(layout.measurement_qubits)
    x_checks = set(layout.x_check_qubits)

    def rec_a(round_index: int, check: int) -> str:
        return f"rec[{-(total - ((round_index - 1) * n_checks + check))}]"

    def rec_b(round_index: int, check: int) -> str:
        return f"rec[{-(total - (rounds * n_checks + (round_index - 1) * n_checks + check))}]"

    def rec_ro_a(data_bit: int) -> str:
        return f"rec[{-(total - (2 * rounds * n_checks + data_bit))}]"

    def rec_ro_b(data_bit: int) -> str:
        return f"rec[{-(total - (2 * rounds * n_checks + n_data + data_bit))}]"

    supports_a = _final_readout_supports_cached(distance, rounds, "x")
    supports_b = _final_readout_supports_cached(distance, rounds, "z")

    annotations: list[str] = []
    for i, qubit in enumerate(check_qubits):
        x, y = layout.qubit_coords[qubit]
        annotations.append(f"DETECTOR({x}, {y}, 1) {rec_a(1, i)} {rec_b(1, i)}")
    for round_index in range(2, rounds + 1):
        for i, qubit in enumerate(check_qubits):
            x, y = layout.qubit_coords[qubit]
            annotations.append(
                f"DETECTOR({x}, {y}, {round_index}, 0) "
                f"{rec_a(round_index, i)} {rec_a(round_index - 1, i)}",
            )
        for i, qubit in enumerate(check_qubits):
            x, y = layout.qubit_coords[qubit]
            annotations.append(
                f"DETECTOR({x}, {y}, {round_index}, 1) "
                f"{rec_b(round_index, i)} {rec_b(round_index - 1, i)}",
            )
    for i, qubit in enumerate(check_qubits):
        x, y = layout.qubit_coords[qubit]
        supports, rec_ro = (
            (supports_a, rec_ro_a) if qubit in x_checks else (supports_b, rec_ro_b)
        )
        readout_recs = " ".join(rec_ro(bit) for bit in supports[qubit])
        annotations.append(
            f"DETECTOR({x}, {y}, {rounds + 1}) "
            f"{readout_recs} {rec_a(rounds, i)} {rec_b(rounds, i)}",
        )

    data_index = {qubit: i for i, qubit in enumerate(layout.data_qubits)}
    annotations.append(
        "OBSERVABLE_INCLUDE(0) "
        + " ".join(rec_ro_b(data_index[qubit]) for qubit in layout.gamma_z_qubits),
    )
    annotations.append(
        "OBSERVABLE_INCLUDE(1) "
        + " ".join(rec_ro_a(data_index[qubit]) for qubit in layout.gamma_x_qubits),
    )

    circuit = stim.Circuit("\n".join(lines + annotations) + "\n")
    if circuit.num_measurements != total:
        raise RuntimeError(
            f"assembled circuit has {circuit.num_measurements} measurements, expected {total}",
        )
    if circuit.num_detectors != 2 * rounds * n_checks:
        raise RuntimeError(
            f"assembled circuit has {circuit.num_detectors} detectors, "
            f"expected {2 * rounds * n_checks}",
        )
    return Bell3DCircuit(
        distance=distance,
        rounds=rounds,
        q=q,
        p_bell=p_bell,
        p_data=p_data,
        circuit=circuit,
        layout=layout,
        support_a=_support_matrix(layout, supports_a),
        support_b=_support_matrix(layout, supports_b),
    )


def build_matching(bell: Bell3DCircuit):
    """PyMatching MWPM decoder from the circuit's decomposed detector error model."""

    import pymatching

    dem = bell.circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)

"""Stim built-in rotated surface-code helpers for logical Bell data.

Stim does not provide a built-in logical Bell-resource circuit, so this module
splices together Stim's rotated memory schedules. Patch A uses the memory-X
setup/syndrome schedule and patch B uses memory-Z. The combined circuit is:
setup, first transversal CNOT A->B, transversal F_in on B, independent
single-qubit E_Bell on B, syndrome extraction, second transversal CNOT A->B,
then branched final X/Z readout.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
import stim


BellFrame = Literal["I", "X", "Y", "Z"]
FRAME_ORDER: tuple[BellFrame, ...] = ("I", "X", "Y", "Z")

FRAME_TO_BITS: dict[BellFrame, tuple[int, int]] = {
    "I": (0, 0),
    "X": (1, 0),
    "Y": (1, 1),
    "Z": (0, 1),
}


@dataclass(frozen=True)
class StimPatchLayout:
    """Measurement geometry extracted from Stim's rotated memory circuit."""

    distance: int
    rounds: int
    width: int
    measurement_qubits: tuple[int, ...]
    data_qubits: tuple[int, ...]
    x_check_qubits: tuple[int, ...]
    z_check_qubits: tuple[int, ...]
    gamma_x_qubits: tuple[int, ...]
    gamma_z_qubits: tuple[int, ...]
    qubit_coords: dict[int, tuple[int, int]]

    @property
    def num_checks_per_round(self) -> int:
        return len(self.measurement_qubits)

    @property
    def num_data_qubits(self) -> int:
        return len(self.data_qubits)

    @property
    def num_syndrome_bits(self) -> int:
        return 2 * self.num_checks_per_round

    @property
    def num_readout_bits(self) -> int:
        return self.num_syndrome_bits

    @property
    def num_record_bits(self) -> int:
        return self.num_syndrome_bits + self.num_readout_bits

    @property
    def structured_record_shape(self) -> tuple[int, int, int, int, int]:
        return (2, 2, self.width, self.width, 2)

    @property
    def gamma_z(self) -> tuple[int, ...]:
        """Stim's logical-Z observable chain for final Z readout."""

        return self.gamma_z_qubits

    @property
    def gamma_x(self) -> tuple[int, ...]:
        """Stim's logical-X observable chain for final X readout."""

        return self.gamma_x_qubits


def validate_distance(distance: int) -> None:
    if distance < 2:
        raise ValueError("distance must be at least 2")


def _targets(line: str) -> tuple[int, ...]:
    return tuple(int(part) for part in line.split()[1:])


def _without_final_readout_noise(circuit_text: str) -> str:
    lines = circuit_text.splitlines()
    final_m = max(i for i, line in enumerate(lines) if line.startswith(("M ", "MX ")))
    previous = final_m - 1
    if previous >= 0 and lines[previous].startswith(("X_ERROR(", "Z_ERROR(")):
        del lines[previous]
    return "\n".join(lines) + "\n"


def build_rotated_memory(
    *,
    basis: Literal["x", "z"],
    distance: int,
    rounds: int,
    q: float,
) -> stim.Circuit:
    """Build Stim's rotated memory circuit with final readout noise removed."""

    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be in [0, 1]")
    task = f"surface_code:rotated_memory_{basis}"
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        before_measure_flip_probability=q,
    )
    return stim.Circuit(_without_final_readout_noise(str(circuit)))


def patch_layout(*, distance: int, rounds: int) -> StimPatchLayout:
    """Extract raw-measurement geometry from Stim's rotated memory-Z circuit."""

    validate_distance(distance)
    circuit_z = build_rotated_memory(basis="z", distance=distance, rounds=1, q=0.0)
    circuit_x = build_rotated_memory(basis="x", distance=distance, rounds=1, q=0.0)
    coords_raw = circuit_z.get_final_qubit_coordinates()
    qubit_coords = {int(q): (int(v[0]), int(v[1])) for q, v in coords_raw.items()}
    lines = str(circuit_z).splitlines()
    measurement_qubits: tuple[int, ...] | None = None
    data_qubits: tuple[int, ...] | None = None
    h_qubits: set[int] = set()
    for line in lines:
        if line.startswith("H ") and measurement_qubits is None:
            h_qubits.update(_targets(line))
        elif line.startswith("MR "):
            measurement_qubits = _targets(line)
        elif line.startswith("M "):
            data_qubits = _targets(line)
    if measurement_qubits is None or data_qubits is None:
        raise RuntimeError("failed to parse Stim rotated memory circuit")
    x_checks = tuple(q for q in measurement_qubits if q in h_qubits)
    z_checks = tuple(q for q in measurement_qubits if q not in h_qubits)
    gamma_z = _observable_qubits(circuit_z, data_qubits)
    gamma_x = _observable_qubits(circuit_x, data_qubits)
    width = max(max(coord) for coord in qubit_coords.values()) + 1
    return StimPatchLayout(
        distance=distance,
        rounds=rounds,
        width=width,
        measurement_qubits=measurement_qubits,
        data_qubits=data_qubits,
        x_check_qubits=x_checks,
        z_check_qubits=z_checks,
        gamma_x_qubits=gamma_x,
        gamma_z_qubits=gamma_z,
        qubit_coords=qubit_coords,
    )


def _observable_qubits(circuit: stim.Circuit, data_qubits: tuple[int, ...]) -> tuple[int, ...]:
    for line in reversed(str(circuit).splitlines()):
        if line.startswith("OBSERVABLE_INCLUDE"):
            result: list[int] = []
            for token in line.split()[1:]:
                if not token.startswith("rec[-"):
                    continue
                offset = int(token.removeprefix("rec[-").removesuffix("]"))
                result.append(data_qubits[len(data_qubits) - offset])
            if not result:
                raise RuntimeError("failed to parse observable include targets")
            return tuple(result)
    raise RuntimeError("generated circuit has no observable include")


def _detector_coord(line: str) -> tuple[int, int] | None:
    if not line.startswith("DETECTOR("):
        return None
    inside = line.split(")", 1)[0].removeprefix("DETECTOR(")
    parts = [part.strip() for part in inside.split(",")]
    if len(parts) < 2:
        return None
    return int(float(parts[0])), int(float(parts[1]))


def _rec_offsets(line: str) -> tuple[int, ...]:
    offsets: list[int] = []
    for token in line.split():
        if token.startswith("rec[-"):
            offsets.append(int(token.removeprefix("rec[-").removesuffix("]")))
    return tuple(offsets)


@lru_cache(maxsize=None)
def _final_readout_supports_cached(
    distance: int,
    rounds: int,
    basis: Literal["x", "z"],
) -> dict[int, tuple[int, ...]]:
    """Map final readout-derived check qubits to data-bit supports.

    Stim's final detector definitions contain both final data readout records
    and, when applicable, the previous measured check record. For stabilizer
    syndrome values we keep only the final data readout records.
    """

    layout = patch_layout(distance=distance, rounds=rounds)
    circuit = build_rotated_memory(basis=basis, distance=distance, rounds=rounds, q=0.0)
    lines = str(circuit).splitlines()
    final_m = max(i for i, line in enumerate(lines) if line.startswith(("M ", "MX ")))
    data_qubits = _targets(lines[final_m])
    if data_qubits != layout.data_qubits:
        raise RuntimeError(
            "Stim final readout target order does not match layout.data_qubits; "
            "cannot safely map readout bits to stabilizer supports"
        )
    n_data = len(data_qubits)
    coord_to_check = {layout.qubit_coords[q]: q for q in layout.measurement_qubits}
    supports: dict[int, tuple[int, ...]] = {}
    for line in lines[final_m + 1 :]:
        if line.startswith("OBSERVABLE_INCLUDE"):
            break
        coord = _detector_coord(line)
        if coord is None:
            continue
        if coord not in coord_to_check:
            raise RuntimeError(f"final detector coordinate {coord} is not a check location")
        support = tuple(n_data - offset for offset in _rec_offsets(line) if offset <= n_data)
        if not support:
            raise RuntimeError(f"final detector at {coord} has no final readout support")
        supports[coord_to_check[coord]] = support
    expected = layout.x_check_qubits if basis == "x" else layout.z_check_qubits
    missing = set(expected) - set(supports)
    if missing:
        raise RuntimeError(f"missing final {basis.upper()} readout supports for checks {sorted(missing)}")
    return supports


def _final_readout_supports(
    *,
    layout: StimPatchLayout,
    basis: Literal["x", "z"],
) -> dict[int, tuple[int, ...]]:
    return _final_readout_supports_cached(layout.distance, layout.rounds, basis)


def _readout_syndrome(
    readout: np.ndarray,
    *,
    layout: StimPatchLayout,
    basis: Literal["x", "z"],
) -> np.ndarray:
    supports = _final_readout_supports(layout=layout, basis=basis)
    check_index = {q: i for i, q in enumerate(layout.measurement_qubits)}
    out = np.zeros(layout.num_checks_per_round, dtype=np.bool_)
    for check, support in supports.items():
        out[check_index[check]] = np.bitwise_xor.reduce(readout[list(support)], initial=False)
    return out


def _readout_syndrome_for_checks(
    readout: np.ndarray,
    *,
    layout: StimPatchLayout,
    basis: Literal["x", "z"],
    checks: tuple[int, ...],
) -> np.ndarray:
    syndrome = _readout_syndrome(readout, layout=layout, basis=basis)
    keep = set(checks)
    return np.asarray(
        [syndrome[i] if q in keep else False for i, q in enumerate(layout.measurement_qubits)],
        dtype=np.bool_,
    )


def normalize_frame_probs(probs: dict[str, float] | None) -> np.ndarray:
    if probs is None:
        return np.full(4, 0.25, dtype=np.float64)
    values = np.array([float(probs.get(frame, 0.0)) for frame in ("I", "X", "Y", "Z")])
    if np.any(values < 0):
        raise ValueError("frame probabilities must be nonnegative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("at least one frame probability must be positive")
    return values / total


def sample_frame(rng: np.random.Generator, probs: np.ndarray) -> BellFrame:
    return FRAME_ORDER[int(rng.choice(4, p=probs))]


def _validate_probability(name: str, value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1]")


def _patch_circuit_parts(circuit: stim.Circuit) -> tuple[list[str], list[str]]:
    lines = [line for line in str(circuit).splitlines() if not line.startswith("QUBIT_COORDS")]
    first_tick = next(i for i, line in enumerate(lines) if line == "TICK")
    reset_lines = lines[:first_tick]
    body_lines = [
        line
        for line in lines[first_tick + 1 :]
        if not line.startswith(("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"))
    ]
    final_measure = max(i for i, line in enumerate(body_lines) if line.startswith(("M ", "MX ")))
    del body_lines[final_measure:]
    if final_measure > 0 and body_lines[final_measure - 1].startswith(("X_ERROR(", "Z_ERROR(")):
        del body_lines[final_measure - 1]
    return reset_lines, body_lines


def _offset_qubit_targets(line: str, offset: int) -> str:
    if offset == 0:
        return line
    op = line.split(" ", 1)[0]
    if op in {"R", "RX", "H", "CX", "X", "Y", "Z", "MR", "M", "MX"} or op.startswith(
        ("X_ERROR(", "Y_ERROR(", "Z_ERROR("),
    ):
        head, tail = line.split(" ", 1)
        return head + " " + " ".join(str(int(t) + offset) for t in tail.split())
    return line


def _offset_lines(lines: list[str], offset: int) -> list[str]:
    return [_offset_qubit_targets(line, offset) for line in lines]


def _transversal_pauli_line(frame: BellFrame, qubits: list[int]) -> str | None:
    if frame == "I":
        return None
    return frame + " " + " ".join(str(q) for q in qubits)


def build_bell_circuit(
    *,
    distance: int,
    rounds: int,
    q: float,
    frame: BellFrame,
    p_bell: float,
) -> tuple[stim.Circuit, StimPatchLayout]:
    """Build the two-patch circuit up to the post-syndrome tCNOT."""

    _validate_probability("p_bell", p_bell)
    layout = patch_layout(distance=distance, rounds=rounds)
    a = build_rotated_memory(basis="x", distance=distance, rounds=rounds, q=q)
    b = build_rotated_memory(basis="z", distance=distance, rounds=rounds, q=q)
    a_resets, a_body = _patch_circuit_parts(a)
    b_resets, b_body = _patch_circuit_parts(b)
    offset = a.num_qubits

    data_b_by_coord = {layout.qubit_coords[q]: q + offset for q in layout.data_qubits}
    cnot_targets: list[str] = []
    for qa in layout.data_qubits:
        qb = data_b_by_coord[layout.qubit_coords[qa]]
        cnot_targets.extend([str(qa), str(qb)])
    b_data = [q + offset for q in layout.data_qubits]

    lines: list[str] = []
    lines.extend(a_resets)
    lines.extend(_offset_lines(b_resets, offset))
    lines.append("TICK")
    lines.append("CX " + " ".join(cnot_targets))
    line = _transversal_pauli_line(frame, b_data)
    if line is not None:
        lines.append(line)
    if p_bell > 0.0:
        lines.append(f"DEPOLARIZE1({p_bell}) " + " ".join(str(q) for q in b_data))
    lines.append("TICK")
    lines.extend(a_body)
    lines.append("TICK")
    lines.extend(_offset_lines(b_body, offset))
    lines.append("TICK")
    lines.append("CX " + " ".join(cnot_targets))
    return stim.Circuit("\n".join(lines) + "\n"), layout


def structured_record_from_components(
    layout: StimPatchLayout,
    *,
    syndrome_a: np.ndarray,
    syndrome_b: np.ndarray,
    readout_syndrome_a: np.ndarray,
    readout_syndrome_b: np.ndarray,
) -> np.ndarray:
    """Embed measured and readout-derived syndromes into geometry."""

    out = np.zeros(layout.structured_record_shape, dtype=np.bool_)
    for layer, syndromes in enumerate(
        ((syndrome_a[-1], syndrome_b[-1]), (readout_syndrome_a, readout_syndrome_b)),
    ):
        for patch_index, syndrome in enumerate(syndromes):
            q_to_bit = {q: bool(syndrome[i]) for i, q in enumerate(layout.measurement_qubits)}
            for q in layout.x_check_qubits:
                x, y = layout.qubit_coords[q]
                out[layer, 0, y, x, patch_index] = q_to_bit[q]
            for q in layout.z_check_qubits:
                x, y = layout.qubit_coords[q]
                out[layer, 1, y, x, patch_index] = q_to_bit[q]
    return out


def _logical_parity(readout: np.ndarray, *, layout: StimPatchLayout, logical: Literal["x", "z"]) -> int:
    chain = layout.gamma_z if logical == "z" else layout.gamma_x
    data_index = {q: i for i, q in enumerate(layout.data_qubits)}
    return int(np.bitwise_xor.reduce(readout[[data_index[q] for q in chain]], initial=False))


def _observed_logicals(
    *,
    layout: StimPatchLayout,
    z_readout_a: np.ndarray,
    x_readout_a: np.ndarray,
    x_readout_b: np.ndarray,
    z_readout_b: np.ndarray,
) -> tuple[int, int]:
    z_observed = _logical_parity(z_readout_b, layout=layout, logical="z")
    x_observed = _logical_parity(x_readout_a, layout=layout, logical="x")
    return z_observed, x_observed


def _branch_final_readouts(
    sim: stim.TableauSimulator,
    *,
    layout: StimPatchLayout,
    readout_noise: bool,
    p_ro: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    offset = max(layout.qubit_coords) + 1
    a_data = list(layout.data_qubits)
    b_data = [q + offset for q in layout.data_qubits]

    z_sim = sim.copy()
    z_bits = np.asarray(z_sim.measure_many(*(a_data + b_data)), dtype=np.bool_)
    z_readout_a = z_bits[: layout.num_data_qubits].copy()
    z_readout_b = z_bits[layout.num_data_qubits :].copy()

    x_sim = sim.copy()
    x_sim.h(*(a_data + b_data))
    x_bits = np.asarray(x_sim.measure_many(*(a_data + b_data)), dtype=np.bool_)
    x_readout_a = x_bits[: layout.num_data_qubits].copy()
    x_readout_b = x_bits[layout.num_data_qubits :].copy()

    if readout_noise and p_ro > 0:
        z_readout_a ^= rng.random(layout.num_data_qubits) < p_ro
        z_readout_b ^= rng.random(layout.num_data_qubits) < p_ro
        x_readout_a ^= rng.random(layout.num_data_qubits) < p_ro
        x_readout_b ^= rng.random(layout.num_data_qubits) < p_ro
    return z_readout_a, z_readout_b, x_readout_a, x_readout_b


def sample_offline_shot(
    *,
    distance: int,
    rounds: int,
    frame: BellFrame,
    p_bell: float,
    q: float,
    readout_noise: bool,
    p_ro: float,
    rng: np.random.Generator,
    stim_seed: int,
) -> dict[str, np.ndarray | int | str]:
    """Sample one two-patch stabilizer-syndrome shot from the combined circuit."""

    circuit, layout = build_bell_circuit(
        distance=distance,
        rounds=rounds,
        q=q,
        frame=frame,
        p_bell=p_bell,
    )
    sim = stim.TableauSimulator(seed=stim_seed)
    sim.do(circuit)
    record = np.asarray(sim.current_measurement_record(), dtype=np.bool_)
    n_checks = layout.num_checks_per_round
    a_len = rounds * n_checks
    syndrome_a = record[:a_len].reshape((rounds, n_checks))
    syndrome_b = record[a_len : 2 * a_len].reshape((rounds, n_checks))
    z_readout_a, z_readout_b, x_readout_a, x_readout_b = _branch_final_readouts(
        sim,
        layout=layout,
        readout_noise=readout_noise,
        p_ro=p_ro,
        rng=rng,
    )

    syndrome = np.concatenate([syndrome_a[-1], syndrome_b[-1]]).astype(np.bool_, copy=False)
    # Each patch's readout syndrome MUST be taken in that patch's own memory
    # basis: patch A is rotated_memory_x, so its X-checks (from the X-basis
    # readout) are the stabilizers that are deterministic (=0) at zero noise and
    # fire only on real errors; patch B is rotated_memory_z, so its Z-checks (from
    # the Z-basis readout) are the trivial-at-p=0 syndromes. (Using the opposite
    # basis -- A's Z-checks / B's X-checks -- gives 50%-random readout syndromes
    # even with no errors, because the two patches are an entangled logical Bell
    # pair and only the native-basis stabilizers are eigen-defined.)
    readout_syndrome_a = _readout_syndrome_for_checks(
        x_readout_a,
        layout=layout,
        basis="x",
        checks=layout.x_check_qubits,
    )
    readout_syndrome_b = _readout_syndrome_for_checks(
        z_readout_b,
        layout=layout,
        basis="z",
        checks=layout.z_check_qubits,
    )
    readout_syndrome = np.concatenate([readout_syndrome_a, readout_syndrome_b]).astype(
        np.bool_,
        copy=False,
    )
    structured_record = structured_record_from_components(
        layout,
        syndrome_a=syndrome_a,
        syndrome_b=syndrome_b,
        readout_syndrome_a=readout_syndrome_a,
        readout_syndrome_b=readout_syndrome_b,
    )
    record = np.concatenate([syndrome, readout_syndrome]).astype(np.bool_, copy=False)

    z_ref, x_ref = FRAME_TO_BITS[frame]
    z_observed, x_observed = _observed_logicals(
        layout=layout,
        z_readout_a=z_readout_a,
        x_readout_a=x_readout_a,
        x_readout_b=x_readout_b,
        z_readout_b=z_readout_b,
    )
    ell_z = z_observed ^ z_ref
    ell_x = x_observed ^ x_ref
    label = 2 * ell_z + ell_x
    return {
        "raw_records": record,
        "structured_records": structured_record,
        "syndromes": syndrome,
        "readout_syndrome": readout_syndrome,
        "input_frame": frame,
        "ell_z": int(ell_z),
        "ell_x": int(ell_x),
        "label": int(label),
    }

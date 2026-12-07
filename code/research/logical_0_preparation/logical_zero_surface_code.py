"""Logical |0> surface-code preparation in the bit-flip sector.

This module keeps only the core pieces needed for the partial-gap experiment:

* build the phenomenological-noise PyMatching graph
* sample a physical error history and its perfect-final-measurement variant
* evaluate fixed logical sectors W_0(h), W_1(h)
* evaluate the free-top graph for min_h W_0(h), min_h W_1(h)
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))

import pymatching


@dataclass(frozen=True)
class FaultMechanism:
    """One independent physical fault used for sampling and graph construction."""

    detectors: tuple[int, ...]
    probability: float
    logical: bool = False


@dataclass(frozen=True)
class PreparationCode:
    distance: int
    rounds: int
    num_checks: int
    num_detectors: int
    logical_node: int | None
    matching: pymatching.Matching
    mechanisms: tuple[FaultMechanism, ...]


@dataclass(frozen=True)
class MatchingScenario:
    """One sampled shot, with noisy and perfect-final detector syndromes."""

    real_detector_syndrome: np.ndarray
    perfect_final_detector_syndrome: np.ndarray
    real_top_detectors: np.ndarray
    perfect_final_top_detectors: np.ndarray
    real_faults: tuple[FaultMechanism, ...]
    perfect_final_faults: tuple[FaultMechanism, ...]
    actual_logical: int
    perfect_final_prediction: int
    perfect_final_correct: bool
    perfect_final_weight: float


@dataclass(frozen=True)
class GroundTruthError:
    """Stored data needed to re-check perfect-final decoding correctness."""

    distance: int
    rounds: int
    p: float
    q: float
    real_detector_syndrome: np.ndarray
    perfect_final_detector_syndrome: np.ndarray
    real_top_detectors: np.ndarray
    perfect_final_top_detectors: np.ndarray
    logical_parity: int


@dataclass(frozen=True)
class FreeTopMatching:
    """Matching graph with explicit logical and free-top parity nodes."""

    distance: int
    rounds: int
    num_checks: int
    num_detectors: int
    logical_node: int
    top_node: int
    matching: pymatching.Matching


def _check_index(row: int, col: int, width: int) -> int:
    return row * width + col


def _detector_index(time: int, check: int, num_checks: int) -> int:
    # Detection times are 1, ..., rounds + 1; store them densely from zero.
    return (time - 1) * num_checks + check


def _edge_weight(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probabilities must satisfy 0 < probability < 1")
    return math.log((1.0 - probability) / probability)


def _add_matching_edge(
    matching: pymatching.Matching,
    detectors: tuple[int, ...],
    probability: float,
    logical: bool,
    logical_node: int | None = None,
) -> None:
    """Add one graphlike fault to a PyMatching graph."""

    weight = _edge_weight(probability)
    fault_ids = {0} if logical else set()

    if len(detectors) == 1:
        if logical_node is None or not logical:
            matching.add_boundary_edge(detectors[0], weight=weight, fault_ids=fault_ids)
        else:
            matching.add_edge(
                detectors[0],
                logical_node,
                weight=weight,
                fault_ids=fault_ids,
            )
    elif len(detectors) == 2:
        matching.add_edge(
            detectors[0],
            detectors[1],
            weight=weight,
            fault_ids=fault_ids,
        )
    else:
        raise ValueError("graphlike faults must touch one or two detectors")


def final_detector_indices(code: PreparationCode) -> np.ndarray:
    """Indices of the final detector layer, ordered row-major."""

    start = code.rounds * code.num_checks
    return np.arange(start, start + code.num_checks, dtype=np.int64)


def final_layer_detector_indices(code: PreparationCode) -> np.ndarray:
    """Backward-compatible alias."""

    return final_detector_indices(code)


def parse_binary_vector(text: str, expected_length: int) -> np.ndarray:
    """Parse 0101, 0,1,0,1, or whitespace-separated binary input."""

    bits = [char for char in text if char in "01"]
    ignored = [char for char in text if char not in "01, \t\r\n"]
    if ignored:
        raise ValueError(f"binary vector contains invalid characters: {ignored[:5]}")
    if len(bits) != expected_length:
        raise ValueError(
            f"binary vector has length {len(bits)}, expected {expected_length}",
        )
    return np.asarray([int(bit) for bit in bits], dtype=np.uint8)


def bits_to_string(bits: np.ndarray) -> str:
    return "".join(str(int(bit)) for bit in np.asarray(bits, dtype=np.uint8).ravel())


def syndrome_with_final_detectors(
    code: PreparationCode,
    final_detectors: np.ndarray,
    base_syndrome: np.ndarray | None = None,
) -> np.ndarray:
    """Return a full detector syndrome with the final layer replaced."""

    final_bits = np.asarray(final_detectors, dtype=np.uint8).ravel()
    if final_bits.size != code.num_checks:
        raise ValueError(
            f"final detector layer has length {final_bits.size}, "
            f"expected {code.num_checks}",
        )

    if base_syndrome is None:
        syndrome = np.zeros(code.num_detectors, dtype=np.uint8)
    else:
        syndrome = np.asarray(base_syndrome, dtype=np.uint8).ravel().copy()
        if syndrome.size != code.num_detectors:
            raise ValueError(
                f"base syndrome has length {syndrome.size}, "
                f"expected {code.num_detectors}",
            )

    syndrome[final_detector_indices(code)] = final_bits
    return syndrome


def syndrome_with_final_layer(
    code: PreparationCode,
    final_layer: np.ndarray,
    base_syndrome: np.ndarray | None = None,
) -> np.ndarray:
    """Backward-compatible alias."""

    return syndrome_with_final_detectors(code, final_layer, base_syndrome)


def iter_spatial_faults(
    distance: int,
    p: float,
    time: int,
    logical_boundary_node: bool = False,
):
    """Yield data X faults for one syndrome-detection time.

    Without an explicit logical node, logical fault IDs mark a representative
    horizontal cut. With an explicit logical node, bottom-boundary faults connect
    to that node and define the odd logical sector used by W_0/W_1 decoding.
    """

    if p == 0.0:
        return

    height = distance - 1
    width = distance
    num_checks = height * width
    cut = height // 2

    def det(row: int, col: int) -> int:
        return _detector_index(time, _check_index(row, col, width), num_checks)

    for row in range(height - 1):
        for col in range(width):
            crosses_logical_cut = (row + 1 == cut) and not logical_boundary_node
            yield FaultMechanism(
                detectors=(det(row, col), det(row + 1, col)),
                probability=p,
                logical=crosses_logical_cut,
            )

    for row in range(height):
        for col in range(width - 1):
            yield FaultMechanism(
                detectors=(det(row, col), det(row, col + 1)),
                probability=p,
            )

    for col in range(width):
        yield FaultMechanism(detectors=(det(0, col),), probability=p)
        yield FaultMechanism(
            detectors=(det(height - 1, col),),
            probability=p,
            logical=logical_boundary_node,
        )


def iter_measurement_faults(distance: int, q: float, time: int):
    """Yield measurement faults for one noisy syndrome-measurement round."""

    if q == 0.0:
        return

    num_checks = (distance - 1) * distance
    for check in range(num_checks):
        yield FaultMechanism(
            detectors=(
                _detector_index(time, check, num_checks),
                _detector_index(time + 1, check, num_checks),
            ),
            probability=q,
        )


def build_logical_zero_preparation(
    distance: int,
    rounds: int | None = None,
    p: float = 0.001,
    q: float = 0.001,
    add_logical_node: bool = False,
) -> PreparationCode:
    """Build the logical |0> preparation matching graph."""

    if distance < 3:
        raise ValueError("distance must be at least 3")
    if not 0.0 <= p < 1.0:
        raise ValueError("p must satisfy 0 <= p < 1")
    if not 0.0 <= q < 1.0:
        raise ValueError("q must satisfy 0 <= q < 1")
    if rounds is None:
        rounds = distance
    if rounds < 1:
        raise ValueError("rounds must be at least 1")

    num_checks = (distance - 1) * distance
    num_detectors = (rounds + 1) * num_checks
    logical_node = num_detectors if add_logical_node else None
    matching = pymatching.Matching()
    mechanisms: list[FaultMechanism] = []

    for time in range(1, rounds + 1):
        mechanisms.extend(
            iter_spatial_faults(
                distance,
                p,
                time,
                logical_boundary_node=add_logical_node,
            ),
        )
        mechanisms.extend(iter_measurement_faults(distance, q, time))

    for mechanism in mechanisms:
        _add_matching_edge(
            matching,
            mechanism.detectors,
            mechanism.probability,
            mechanism.logical,
            logical_node,
        )

    return PreparationCode(
        distance=distance,
        rounds=rounds,
        num_checks=num_checks,
        num_detectors=num_detectors,
        logical_node=logical_node,
        matching=matching,
        mechanisms=tuple(mechanisms),
    )


def decode_with_logical_node_parity(
    code: PreparationCode,
    syndrome: np.ndarray,
    logical_parity: int,
) -> tuple[np.ndarray, float]:
    """Decode after fixing the explicit logical node to parity 0 or 1."""

    if code.logical_node is None:
        raise ValueError("build the code with add_logical_node=True first")
    if logical_parity not in (0, 1):
        raise ValueError("logical_parity must be 0 or 1")

    detector_syndrome = np.asarray(syndrome, dtype=np.uint8).ravel()
    if detector_syndrome.size != code.num_detectors:
        raise ValueError(
            f"syndrome has length {detector_syndrome.size}, "
            f"expected {code.num_detectors}",
        )

    extended = np.zeros(code.matching.num_nodes, dtype=np.uint8)
    extended[: code.num_detectors] = detector_syndrome
    extended[code.logical_node] = logical_parity
    correction, weight = code.matching.decode(extended, return_weight=True)
    return np.asarray(correction, dtype=np.uint8), float(weight)


def compute_complementary_gap(
    code: PreparationCode,
    syndrome: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Return fixed-sector weights and the predicted logical parity."""

    if syndrome is None:
        syndrome = np.zeros(code.num_detectors, dtype=np.uint8)

    _, w_even = decode_with_logical_node_parity(code, syndrome, logical_parity=0)
    _, w_odd = decode_with_logical_node_parity(code, syndrome, logical_parity=1)
    gap = w_odd - w_even
    return {
        "gap": gap,
        "w_even": w_even,
        "w_odd": w_odd,
        "predicted_parity": 0 if w_even <= w_odd else 1,
        "abs_gap": abs(gap),
    }


def compute_gap_for_final_detectors(
    code: PreparationCode,
    final_detectors: np.ndarray,
    base_syndrome: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Return fixed-sector weights after replacing the final detector layer."""

    syndrome = syndrome_with_final_detectors(code, final_detectors, base_syndrome)
    return compute_complementary_gap(code, syndrome)


def logical_weights_for_top_syndrome(
    code: PreparationCode,
    top_syndrome: np.ndarray,
    base_syndrome: np.ndarray | None = None,
    actual_logical: int | None = None,
) -> dict[str, float | int | bool]:
    """Return W_0 and W_1 for a supplied final detector layer."""

    result = compute_gap_for_final_detectors(code, top_syndrome, base_syndrome)
    predicted = int(result["predicted_parity"])
    out: dict[str, float | int | bool] = {
        "weight_logical0": float(result["w_even"]),
        "weight_logical1": float(result["w_odd"]),
        "predicted_logical": predicted,
    }
    if actual_logical is not None:
        if actual_logical not in (0, 1):
            raise ValueError("actual_logical must be 0 or 1")
        out["actual_logical"] = actual_logical
        out["correct"] = predicted == actual_logical
    return out


def sample_matching_scenario(
    distance: int,
    rounds: int | None = None,
    p: float = 0.001,
    q: float = 0.001,
    seed: int | None = None,
) -> MatchingScenario:
    """Sample one shot and its perfect-final-measurement counterfactual.

    ``real_detector_syndrome`` includes measurement faults on every measurement
    layer. ``perfect_final_detector_syndrome`` keeps the same data faults and
    earlier measurement faults, but removes measurement faults connecting the
    last noisy round to the final detector layer.
    """

    code = build_logical_zero_preparation(
        distance=distance,
        rounds=rounds,
        p=p,
        q=q,
        add_logical_node=True,
    )
    rng = np.random.default_rng(seed)
    real_syndrome = np.zeros(code.num_detectors, dtype=np.uint8)
    perfect_final_syndrome = np.zeros(code.num_detectors, dtype=np.uint8)
    real_faults: list[FaultMechanism] = []
    perfect_final_faults: list[FaultMechanism] = []
    actual_logical = 0

    for time in range(1, code.rounds + 1):
        for mechanism in iter_spatial_faults(
            distance,
            p,
            time,
            logical_boundary_node=True,
        ):
            if rng.random() >= mechanism.probability:
                continue
            real_faults.append(mechanism)
            perfect_final_faults.append(mechanism)
            for detector in mechanism.detectors:
                real_syndrome[detector] ^= 1
                perfect_final_syndrome[detector] ^= 1
            if mechanism.logical:
                actual_logical ^= 1

        for mechanism in iter_measurement_faults(distance, q, time):
            if rng.random() >= mechanism.probability:
                continue
            real_faults.append(mechanism)
            if time < code.rounds:
                perfect_final_faults.append(mechanism)
            for detector in mechanism.detectors:
                real_syndrome[detector] ^= 1
                if time < code.rounds:
                    perfect_final_syndrome[detector] ^= 1

    perfect_final_result = compute_complementary_gap(code, perfect_final_syndrome)
    prediction = int(perfect_final_result["predicted_parity"])
    weight = min(
        float(perfect_final_result["w_even"]),
        float(perfect_final_result["w_odd"]),
    )
    top_indices = final_detector_indices(code)

    return MatchingScenario(
        real_detector_syndrome=real_syndrome,
        perfect_final_detector_syndrome=perfect_final_syndrome,
        real_top_detectors=real_syndrome[top_indices].copy(),
        perfect_final_top_detectors=perfect_final_syndrome[top_indices].copy(),
        real_faults=tuple(real_faults),
        perfect_final_faults=tuple(perfect_final_faults),
        actual_logical=actual_logical,
        perfect_final_prediction=prediction,
        perfect_final_correct=(prediction == actual_logical),
        perfect_final_weight=weight,
    )


def sample_ground_truth_error(
    distance: int,
    rounds: int | None = None,
    p: float = 0.001,
    q: float = 0.001,
    seed: int | None = None,
) -> GroundTruthError:
    """Sample one shot and return reusable correctness-check data."""

    scenario = sample_matching_scenario(distance, rounds, p, q, seed)
    return GroundTruthError(
        distance=distance,
        rounds=scenario.real_detector_syndrome.size // scenario.real_top_detectors.size - 1,
        p=p,
        q=q,
        real_detector_syndrome=scenario.real_detector_syndrome,
        perfect_final_detector_syndrome=scenario.perfect_final_detector_syndrome,
        real_top_detectors=scenario.real_top_detectors,
        perfect_final_top_detectors=scenario.perfect_final_top_detectors,
        logical_parity=scenario.actual_logical,
    )


def is_perfect_final_decoding_correct(
    ground_truth: GroundTruthError | None = None,
    *,
    distance: int | None = None,
    rounds: int | None = None,
    p: float = 0.001,
    q: float = 0.001,
    seed: int | None = None,
) -> bool:
    """Return whether perfect-final decoding predicts the sampled logical parity."""

    if ground_truth is None:
        if distance is None:
            raise ValueError("distance is required when ground_truth is not provided")
        ground_truth = sample_ground_truth_error(distance, rounds, p, q, seed)
    else:
        if distance is None:
            distance = ground_truth.distance
        if rounds is None:
            rounds = ground_truth.rounds
        p = ground_truth.p
        q = ground_truth.q

    code = build_logical_zero_preparation(distance, rounds, p, q, add_logical_node=True)
    result = compute_complementary_gap(code, ground_truth.perfect_final_detector_syndrome)
    return int(result["predicted_parity"]) == ground_truth.logical_parity


def build_free_top_matching(
    distance: int,
    rounds: int | None = None,
    p: float = 0.001,
    q: float = 0.001,
    top_edge_weight: float = 0.0,
) -> FreeTopMatching:
    """Build a graph that minimizes over the unknown final detector layer."""

    code = build_logical_zero_preparation(
        distance=distance,
        rounds=rounds,
        p=p,
        q=q,
        add_logical_node=True,
    )
    if code.logical_node is None:
        raise RuntimeError("logical node was not created")

    top_node = code.num_detectors + 1
    matching = pymatching.Matching()
    for mechanism in code.mechanisms:
        _add_matching_edge(
            matching,
            mechanism.detectors,
            mechanism.probability,
            mechanism.logical,
            code.logical_node,
        )

    for detector in final_detector_indices(code):
        matching.add_edge(int(detector), top_node, weight=top_edge_weight)

    return FreeTopMatching(
        distance=code.distance,
        rounds=code.rounds,
        num_checks=code.num_checks,
        num_detectors=code.num_detectors,
        logical_node=code.logical_node,
        top_node=top_node,
        matching=matching,
    )


def decode_free_top_sector(
    free_top: FreeTopMatching,
    detector_syndrome: np.ndarray,
    logical_parity: int,
    top_parity: int,
) -> tuple[np.ndarray, float]:
    """Decode one logical/top parity sector of the free-top graph."""

    if logical_parity not in (0, 1):
        raise ValueError("logical_parity must be 0 or 1")
    if top_parity not in (0, 1):
        raise ValueError("top_parity must be 0 or 1")

    syndrome = np.asarray(detector_syndrome, dtype=np.uint8).ravel().copy()
    if syndrome.size != free_top.num_detectors:
        raise ValueError(
            f"syndrome has length {syndrome.size}, expected {free_top.num_detectors}",
        )

    syndrome[free_top.rounds * free_top.num_checks : free_top.num_detectors] = 0
    extended = np.zeros(free_top.matching.num_nodes, dtype=np.uint8)
    extended[: free_top.num_detectors] = syndrome
    extended[free_top.logical_node] = logical_parity
    extended[free_top.top_node] = top_parity
    correction, weight = free_top.matching.decode(extended, return_weight=True)
    return np.asarray(correction, dtype=np.uint8), float(weight)


def free_top_four_sector_mwpm(
    free_top: FreeTopMatching,
    detector_syndrome: np.ndarray,
) -> dict[str, object]:
    """Run four MWPM sectors and return min-over-final-layer sector weights."""

    sector_weights: dict[tuple[int, int], float] = {}
    best_sector: tuple[int, int] | None = None
    best_weight = math.inf

    for logical_parity in (0, 1):
        for top_parity in (0, 1):
            _, weight = decode_free_top_sector(
                free_top,
                detector_syndrome,
                logical_parity=logical_parity,
                top_parity=top_parity,
            )
            sector = (logical_parity, top_parity)
            sector_weights[sector] = weight
            if weight < best_weight:
                best_weight = weight
                best_sector = sector

    if best_sector is None:
        raise RuntimeError("no MWPM sector was evaluated")

    logical0_weight = min(sector_weights[(0, 0)], sector_weights[(0, 1)])
    logical1_weight = min(sector_weights[(1, 0)], sector_weights[(1, 1)])
    top_given_logical0 = 0 if sector_weights[(0, 0)] <= sector_weights[(0, 1)] else 1
    top_given_logical1 = 0 if sector_weights[(1, 0)] <= sector_weights[(1, 1)] else 1

    return {
        "sector_weights": sector_weights,
        "best_logical_parity": best_sector[0],
        "best_top_parity": best_sector[1],
        "best_weight": best_weight,
        "logical0_weight": logical0_weight,
        "logical1_weight": logical1_weight,
        "gap": logical1_weight - logical0_weight,
        "abs_gap": abs(logical1_weight - logical0_weight),
        "top_parity_given_logical0": top_given_logical0,
        "top_parity_given_logical1": top_given_logical1,
    }


def exhaustive_final_detector_search(
    code: PreparationCode,
    base_syndrome: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact min_h max(W_0(h), W_1(h)); only feasible for small distances."""

    base = np.asarray(base_syndrome, dtype=np.uint8).ravel().copy()
    base[final_detector_indices(code)] = 0
    best_weight = math.inf
    best_bits: np.ndarray | None = None

    for bits in itertools.product((0, 1), repeat=code.num_checks):
        candidate = np.array(bits, dtype=np.uint8)
        result = compute_gap_for_final_detectors(code, candidate, base)
        weight = max(float(result["w_even"]), float(result["w_odd"]))
        if weight < best_weight:
            best_weight = weight
            best_bits = candidate.copy()

    if best_bits is None:
        raise RuntimeError("exhaustive search evaluated no candidates")
    return best_weight, best_bits


def _print_top_weights(args: argparse.Namespace) -> None:
    code = build_logical_zero_preparation(
        args.distance,
        args.rounds,
        args.p,
        args.q,
        add_logical_node=True,
    )
    if args.final_detectors is not None and args.final_detectors_file is not None:
        raise ValueError("use only one of --final-detectors or --final-detectors-file")
    if args.final_detectors is not None:
        final_layer = parse_binary_vector(args.final_detectors, code.num_checks)
    elif args.final_detectors_file is not None:
        final_layer = parse_binary_vector(args.final_detectors_file.read_text(), code.num_checks)
    else:
        raise ValueError("--top-weights requires --final-detectors or --final-detectors-file")

    result = logical_weights_for_top_syndrome(code, final_layer)
    print(f"MWPM weight logical parity 0: {result['weight_logical0']:.8g}")
    print(f"MWPM weight logical parity 1: {result['weight_logical1']:.8g}")
    print(f"predicted logical parity: {result['predicted_logical']}")


def _print_sampled_top_weights(args: argparse.Namespace) -> None:
    scenario = sample_matching_scenario(args.distance, args.rounds, args.p, args.q, args.seed)
    code = build_logical_zero_preparation(
        args.distance,
        args.rounds,
        args.p,
        args.q,
        add_logical_node=True,
    )
    if args.top_weights_shot == "real":
        base = scenario.real_detector_syndrome.copy()
        top_input = scenario.real_top_detectors
    else:
        base = scenario.perfect_final_detector_syndrome.copy()
        top_input = scenario.perfect_final_top_detectors
    base[final_detector_indices(code)] = 0
    result = logical_weights_for_top_syndrome(
        code,
        top_input,
        base,
        actual_logical=scenario.actual_logical,
    )
    print(f"top detector events: {bits_to_string(top_input)}")
    print(f"MWPM weight logical parity 0: {result['weight_logical0']:.8g}")
    print(f"MWPM weight logical parity 1: {result['weight_logical1']:.8g}")
    print(f"predicted logical parity: {result['predicted_logical']}")
    print(f"actual logical parity: {result['actual_logical']}")
    print(f"prediction correct: {result['correct']}")


def _print_perfect_final_check(args: argparse.Namespace) -> None:
    scenario = sample_matching_scenario(args.distance, args.rounds, args.p, args.q, args.seed)
    print(f"actual logical parity: {scenario.actual_logical}")
    print(f"perfect-final predicted logical parity: {scenario.perfect_final_prediction}")
    print(f"perfect-final MWPM weight: {scenario.perfect_final_weight:.8g}")
    print(f"perfect-final decoding correct: {scenario.perfect_final_correct}")


def _print_free_top(args: argparse.Namespace) -> None:
    scenario = sample_matching_scenario(args.distance, args.rounds, args.p, args.q, args.seed)
    free_top = build_free_top_matching(args.distance, args.rounds, args.p, args.q)
    result = free_top_four_sector_mwpm(free_top, scenario.real_detector_syndrome)
    sector_weights = result["sector_weights"]

    print(f"actual logical: {scenario.actual_logical}")
    print(f"visible real top detector events: {bits_to_string(scenario.real_top_detectors)}")
    for logical_parity in (0, 1):
        for top_parity in (0, 1):
            print(
                f"weight logical={logical_parity}, top={top_parity}: "
                f"{sector_weights[(logical_parity, top_parity)]:.8g}",
            )
    print(f"best logical parity: {result['best_logical_parity']}")
    print(f"best top parity: {result['best_top_parity']}")
    print(f"best weight: {result['best_weight']:.8g}")
    print(f"logical0 min-over-top weight: {result['logical0_weight']:.8g}")
    print(f"logical1 min-over-top weight: {result['logical1_weight']:.8g}")
    print(f"free-top gap logical1 - logical0: {result['gap']:.8g}")
    print(
        "free-top predicted logical correct: "
        f"{int(result['best_logical_parity']) == scenario.actual_logical}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Logical |0> preparation graph and fixed-sector MWPM checks.",
    )
    parser.add_argument("-d", "--distance", type=int, default=5)
    parser.add_argument("-r", "--rounds", type=int, default=None)
    parser.add_argument("-p", type=float, default=0.001, help="data bit-flip rate")
    parser.add_argument("-q", type=float, default=0.001, help="measurement error rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-weights", action="store_true")
    parser.add_argument("--top-weights-shot", choices=("real", "perfect-final"))
    parser.add_argument("--final-detectors", "--final-layer", type=str, default=None)
    parser.add_argument(
        "--final-detectors-file",
        "--final-layer-file",
        type=argparse.FileType("r"),
        default=None,
    )
    parser.add_argument("--check-perfect-final", action="store_true")
    parser.add_argument("--free-top-mwpm", action="store_true")
    args = parser.parse_args()

    if args.top_weights:
        _print_top_weights(args)
    elif args.top_weights_shot is not None:
        _print_sampled_top_weights(args)
    elif args.check_perfect_final:
        _print_perfect_final_check(args)
    elif args.free_top_mwpm:
        _print_free_top(args)
    else:
        scenario = sample_matching_scenario(args.distance, args.rounds, args.p, args.q, args.seed)
        print(f"actual logical parity: {scenario.actual_logical}")
        print(f"perfect-final predicted logical parity: {scenario.perfect_final_prediction}")
        print(f"perfect-final decoding correct: {scenario.perfect_final_correct}")


if __name__ == "__main__":
    main()

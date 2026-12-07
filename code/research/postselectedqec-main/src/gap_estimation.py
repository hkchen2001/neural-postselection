# PGEstimator: post-gap estimation for Knill-style QEC via partial syndrome matching.
# Exposes: get_gaps_exhaustive, estimate_partial_gap, double_graph_pg,
#          recursive_shadow_estimation.

import itertools
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pymatching
import scipy.special as spc
from tqdm import tqdm


def compute_full_gap(
    full_matcher: pymatching.Matching,
    full_syndromes: np.ndarray,
) -> np.ndarray:
    """
    Compute the full logical gap for a batch of syndromes.

    The full gap is w(L=1) - w(L=0), where w(L=b) is the MWPM weight when
    the logical detector (last column) is forced to b. A positive gap means
    the decoder prefers L=0; negative means L=1. Valid for k=1 codes only.

    Args:
        full_matcher: PyMatching graph built from the full (unhidden) DEM.
        full_syndromes: shape [shots, num_detectors]. Copied internally; not mutated.

    Returns:
        Full gap per shot, shape [shots].
    """
    # not yet verified by humans
    syndromes = full_syndromes.copy()
    syndromes[:, -1] = 0
    _, w0 = full_matcher.decode_batch(syndromes, return_weights=True)
    syndromes[:, -1] = 1
    _, w1 = full_matcher.decode_batch(syndromes, return_weights=True)
    return w1 - w0


class PGEstimator:
    def __init__(
        self,
        full_matcher: pymatching.Matching,
        num_hidden_detectors: int,
        hidden_layers: List[int] = None,
    ):
        """
        Args:
            full_matcher: PyMatching graph for the full (unhidden) syndrome.
            num_hidden_detectors: Number of detectors per layer (spatial DOF count).
            hidden_layers: Layer indices to hide. Defaults to [0].
        """
        self.num_hidden_detectors = num_hidden_detectors
        self.full_matcher = full_matcher
        self.num_layers = (full_matcher.num_detectors - 1) // num_hidden_detectors

        if hidden_layers is None:
            hidden_layers = [0]

        if not isinstance(hidden_layers, list):
            raise TypeError("hidden_layers must be a list of integers")
        if not all(isinstance(layer, int) for layer in hidden_layers):
            raise TypeError("All elements in hidden_layers must be integers")
        if any(layer < 0 or layer >= self.num_layers for layer in hidden_layers):
            raise ValueError(
                f"hidden_layers out of range. Valid: [0, {self.num_layers - 1}]"
            )
        if len(hidden_layers) == 0:
            raise ValueError("hidden_layers cannot be empty.")
        if len(set(hidden_layers)) == self.num_layers:
            raise ValueError("Cannot hide all layers.")

        self.hidden_layers = sorted(set(hidden_layers))
        self.hidden_layer_set = set(self.hidden_layers)
        self.visible_layers = self._get_visible_layer_indices()
        self.num_visible_layers = len(self.visible_layers)
        self.partial_num_detectors = self.num_visible_layers * num_hidden_detectors + 1

        self.hidden_detector_indices = sorted(
            layer * num_hidden_detectors + pos
            for layer in self.hidden_layers
            for pos in range(num_hidden_detectors)
        )

        self.corner_dets: set = set()
        self.fault_id_to_hidden_detector: Dict[int, int] = {}

        self.open_partial = self.construct_partial_pymatching(open_time_boundary=True)
        self.closed_partial = self.construct_partial_pymatching(open_time_boundary=False)
        self.shadow_matcher, self.fid_map = self.label_shadow_pymatching(full_matcher)

        self.double_matcher = (
            self.construct_double_partial_pymatching()
            if self._is_symmetric_hiding()
            else None
        )

    # ------------------------------------------------------------------
    # Index helpers
    # ------------------------------------------------------------------

    def _flat_to_layer(self, flat_idx: int) -> int:
        """Return layer index of flat_idx, or -1 for the logical detector."""
        if flat_idx == self.full_matcher.num_detectors - 1:
            return -1
        return flat_idx // self.num_hidden_detectors

    def _is_hidden(self, flat_idx: int) -> bool:
        """True if flat_idx belongs to a hidden layer."""
        if flat_idx == self.full_matcher.num_detectors - 1:
            return False
        return self._flat_to_layer(flat_idx) in self.hidden_layer_set

    def _flat_to_coord(self, flat_idx: int) -> Tuple[int, int]:
        """Convert flat index to (layer, position); returns (None, None) for logical."""
        if flat_idx == self.full_matcher.num_detectors - 1:
            return (None, None)
        return (flat_idx // self.num_hidden_detectors, flat_idx % self.num_hidden_detectors)

    def _get_visible_layer_indices(self) -> List[int]:
        return [i for i in range(self.num_layers) if i not in self.hidden_layer_set]

    def _adjust_index_for_hidden_layers(self, flat_idx: int) -> int:
        """Map a full-graph flat index to its position in the partial graph."""
        if flat_idx == self.full_matcher.num_detectors - 1:
            return len(self.visible_layers) * self.num_hidden_detectors
        layer = flat_idx // self.num_hidden_detectors
        position = flat_idx % self.num_hidden_detectors
        num_visible_before = sum(1 for vl in self.visible_layers if vl < layer)
        return num_visible_before * self.num_hidden_detectors + position

    def _is_symmetric_hiding(self) -> bool:
        """True iff hidden_layers == [0, num_layers-1]."""
        return (
            len(self.hidden_layers) == 2
            and self.hidden_layers == [0, self.num_layers - 1]
        )

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def construct_partial_pymatching(
        self, open_time_boundary: bool
    ) -> pymatching.Matching:
        """
        Build a partial matching graph by projecting out hidden layers.

        When open_time_boundary=True, edges that cross into a hidden layer are
        converted to boundary edges and tagged with fault_ids so that
        infer_full_syndrome can reconstruct hidden detector activations.
        """
        new_matcher = pymatching.Matching()
        logical_det = self.full_matcher.num_detectors - 1

        if self.full_matcher.has_boundary_edge(logical_det):
            raise ValueError("Logical detector has a boundary edge.")

        for edge_idx, (a, b, meta) in enumerate(self.full_matcher.edges()):
            w = meta["weight"]

            if a is None:
                if not self._is_hidden(b):
                    new_matcher.add_boundary_edge(
                        self._adjust_index_for_hidden_layers(b),
                        weight=w, merge_strategy="independent",
                    )
            elif b is None:
                if not self._is_hidden(a):
                    new_matcher.add_boundary_edge(
                        self._adjust_index_for_hidden_layers(a),
                        weight=w, merge_strategy="independent",
                    )
            elif self._is_hidden(a) and self._is_hidden(b):
                continue
            elif self._is_hidden(b):
                if a != logical_det and open_time_boundary:
                    self.fault_id_to_hidden_detector[edge_idx] = b
                    adj_a = self._adjust_index_for_hidden_layers(a)
                    new_matcher.add_boundary_edge(
                        adj_a, fault_ids=edge_idx, weight=w, merge_strategy="independent",
                    )
                    if self.full_matcher.has_boundary_edge(a):
                        self.corner_dets.add(adj_a)
            elif self._is_hidden(a):
                if b != logical_det and open_time_boundary:
                    self.fault_id_to_hidden_detector[edge_idx] = a
                    adj_b = self._adjust_index_for_hidden_layers(b)
                    new_matcher.add_boundary_edge(
                        adj_b, fault_ids=edge_idx, weight=w, merge_strategy="independent",
                    )
                    if self.full_matcher.has_boundary_edge(b):
                        self.corner_dets.add(adj_b)
            else:
                new_matcher.add_edge(
                    self._adjust_index_for_hidden_layers(a),
                    self._adjust_index_for_hidden_layers(b),
                    weight=w, merge_strategy="independent",
                )

        return new_matcher

    def construct_double_partial_pymatching(self) -> pymatching.Matching:
        """
        Build the doubled partial graph for symmetric hiding [0, num_layers-1].

        The graph contains two copies of the visible subgraph joined by cross-edges
        at each hidden-layer boundary, weighted at 2x to reflect traversal across
        both hidden boundaries.
        """
        if not self._is_symmetric_hiding():
            raise NotImplementedError(
                f"Requires symmetric hiding [0, {self.num_layers - 1}]. "
                f"Got: {self.hidden_layers}"
            )

        new_matcher = pymatching.Matching()
        logical_det = self.full_matcher.num_detectors - 1
        double_offset = self.full_matcher.num_detectors - 2 * self.num_hidden_detectors

        if self.full_matcher.has_boundary_edge(logical_det):
            raise ValueError("Logical detector has a boundary edge.")

        for edge_idx, (a, b, meta) in enumerate(self.full_matcher.edges()):
            w = meta["weight"]
            a_adj = self._adjust_index_for_hidden_layers(a) if a is not None else None
            b_adj = self._adjust_index_for_hidden_layers(b) if b is not None else None

            if a is None:
                if not self._is_hidden(b):
                    new_matcher.add_boundary_edge(b_adj, weight=w, merge_strategy="independent")
                    new_matcher.add_boundary_edge(b_adj + double_offset, weight=w, merge_strategy="independent")
            elif b is None:
                if not self._is_hidden(a):
                    new_matcher.add_boundary_edge(a_adj, weight=w, merge_strategy="independent")
                    new_matcher.add_boundary_edge(a_adj + double_offset, weight=w, merge_strategy="independent")
            elif self._is_hidden(a) and self._is_hidden(b):
                continue
            elif self._is_hidden(b):
                if a != logical_det:
                    new_matcher.add_edge(
                        a_adj, a_adj + double_offset,
                        fault_ids=edge_idx, weight=2 * w, merge_strategy="independent",
                    )
            elif self._is_hidden(a):
                if b != logical_det:
                    new_matcher.add_edge(
                        b_adj, b_adj + double_offset,
                        fault_ids=edge_idx, weight=2 * w, merge_strategy="independent",
                    )
            else:
                new_matcher.add_edge(a_adj, b_adj, weight=w, merge_strategy="independent")
                new_matcher.add_edge(
                    a_adj + double_offset, b_adj + double_offset,
                    weight=w, merge_strategy="independent",
                )

        return new_matcher

    def label_shadow_pymatching(
        self,
        base_matcher: pymatching.Matching,
    ) -> Tuple[pymatching.Matching, Dict[int, Dict]]:
        """
        Tag every edge of base_matcher with a unique fault_id for shadow-gap tracking.

        Returns (labeled_matcher, fid_map) where fid_map[edge_idx] records the
        shadow-space positions, full coordinates, flat indices, and weight of each edge.
        """
        fid_map: Dict[int, Dict] = {}
        new_matcher = pymatching.Matching()
        logical_det = base_matcher.num_detectors - 1

        if base_matcher.has_boundary_edge(logical_det):
            raise ValueError("Logical detector has a boundary edge.")

        for edge_idx, (a, b, meta) in enumerate(base_matcher.edges()):
            w = meta["weight"]
            a_coord = (None, None) if (a is None or a == logical_det) else self._flat_to_coord(a)
            b_coord = (None, None) if (b is None or b == logical_det) else self._flat_to_coord(b)

            fid_map[edge_idx] = {
                "shadow": (a_coord[1], b_coord[1]),
                "full": (a_coord, b_coord),
                "flat": (a, b),
                "weight": w,
            }

            if a is None:
                new_matcher.add_boundary_edge(
                    b, weight=w, merge_strategy="independent", fault_ids=edge_idx,
                )
            elif b is None:
                new_matcher.add_boundary_edge(
                    a, weight=w, merge_strategy="independent", fault_ids=edge_idx,
                )
            else:
                new_matcher.add_edge(
                    a, b, weight=w, merge_strategy="independent", fault_ids=edge_idx,
                )

        return new_matcher, fid_map

    # ------------------------------------------------------------------
    # Syndrome utilities
    # ------------------------------------------------------------------

    def infer_full_syndrome(
        self,
        boundary: np.ndarray,
        partial_syndrome: np.ndarray,
    ) -> np.ndarray:
        """
        Reconstruct the full syndrome from a partial syndrome and open-boundary decode output.

        Args:
            boundary: fault_id activation array from open_partial.decode_batch
                      (shape: [shots, max_fault_id+1]).
            partial_syndrome: visible-layer detectors + logical bit
                              (shape: [shots, num_visible*num_hidden + 1]).

        Returns:
            Full syndrome array of shape [shots, full_matcher.num_detectors].
        """
        num_shots = partial_syndrome.shape[0]
        num_visible_total = len(self.visible_layers) * self.num_hidden_detectors

        if boundary.shape[0] != num_shots:
            raise ValueError("Boundary and partial syndrome batch sizes don't match.")
        if partial_syndrome.shape[1] != num_visible_total + 1:
            raise ValueError(
                f"Partial syndrome width {partial_syndrome.shape[1]} != expected {num_visible_total + 1}."
            )
        if self.fault_id_to_hidden_detector:
            max_fid = max(self.fault_id_to_hidden_detector)
            if boundary.shape[1] < max_fid + 1:
                raise ValueError(
                    f"Boundary width {boundary.shape[1]} < required {max_fid + 1}."
                )

        full_syndrome = np.zeros(
            (num_shots, self.full_matcher.num_detectors), dtype=boundary.dtype
        )

        for fault_id, hidden_det_idx in self.fault_id_to_hidden_detector.items():
            full_syndrome[:, hidden_det_idx] ^= boundary[:, fault_id]

        for visible_idx, layer in enumerate(self.visible_layers):
            src = slice(visible_idx * self.num_hidden_detectors,
                        (visible_idx + 1) * self.num_hidden_detectors)
            dst = slice(layer * self.num_hidden_detectors,
                        (layer + 1) * self.num_hidden_detectors)
            full_syndrome[:, dst] = partial_syndrome[:, src]

        full_syndrome[:, -1] = partial_syndrome[:, -1]
        return full_syndrome

    def assume_logical(
        self,
        partial_syndromes: np.ndarray,
        logical: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Decode under a fixed logical assumption and score the complementary hypothesis.

        Sets partial_syndromes[:, -1] = logical in-place, decodes with open_partial,
        infers the full syndrome, then decodes that with full_matcher under the
        opposite logical assumption.

        Returns:
            (weights_main, weights_other, boundary_main)
        """
        partial_syndromes[:, -1] = int(logical)
        boundary_main, weights_main = self.open_partial.decode_batch(
            partial_syndromes, return_weights=True
        )
        proposed_full = self.infer_full_syndrome(boundary_main, partial_syndromes)
        proposed_full[:, -1] = int(not logical)
        _, weights_other = self.full_matcher.decode_batch(
            proposed_full, return_weights=True
        )
        return weights_main, weights_other, boundary_main

    def find_critical_string(
        self,
        match_0: np.ndarray,
        match_1: np.ndarray,
    ) -> List[int]:
        """Return fault IDs where the two matchings disagree (XOR discrepancy)."""
        return np.nonzero(match_0 ^ match_1)[1].tolist()

    def get_boundary_weight(
        self,
        matching: pymatching.Matching,
        fault_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Compute total matching weight for each shot given active fault IDs.

        Args:
            matching: A labeled PyMatching graph.
            fault_ids: Boolean array [shots, num_fault_ids] of active fault IDs.

        Returns:
            Weight array of shape [shots].
        """
        num_fids = fault_ids.shape[1]
        weight_arr = np.zeros(num_fids, dtype=np.float64)
        for _, _, meta in matching.edges():
            for fid in meta["fault_ids"]:
                if fid < num_fids:
                    weight_arr[fid] = meta["weight"]
        return fault_ids @ weight_arr

    # ------------------------------------------------------------------
    # Gap estimation
    # ------------------------------------------------------------------

    def recursive_shadow_estimation(
        self,
        partial_syndromes: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Estimate the post-gap via recursive shadow DAG search.

        Kwargs:
            max_depth (int): Max recursion depth for shadow_dag_search. Default 3.
            disable_bar (bool): Suppress tqdm progress bar. Default True.
            verbose (bool): Print per-shot diagnostics. Default False.

        Returns:
            {"inferred_gaps": np.ndarray of shape [num_shots]}
        """

        def estimate_contribution(
            full_syndrome: np.ndarray,
        ) -> Tuple[np.float64, Sequence[int]]:
            temp = full_syndrome.copy()
            temp[-1] = 0
            shadow_edges_0, shadow_weight_0 = self.shadow_matcher.decode_batch(
                temp.reshape(1, -1), return_weights=True
            )
            temp[-1] = 1
            shadow_edges_1, shadow_weight_1 = self.shadow_matcher.decode_batch(
                temp.reshape(1, -1), return_weights=True
            )
            contribution = -1 * max(shadow_weight_0[0], shadow_weight_1[0])
            critical_string = self.find_critical_string(shadow_edges_0, shadow_edges_1)
            return contribution, critical_string

        def shadow_dag_search(
            full_syndrome: np.ndarray,
            contribution: np.float64 = None,
            critical_string: Sequence[int] = None,
            depth: int = 0,
            max_depth: int = np.inf,
        ) -> np.float64:
            if contribution is None:
                contribution, critical_string = estimate_contribution(full_syndrome)

            shadow_locs = set()
            for fid in critical_string:
                for position in self.fid_map[fid]["shadow"]:
                    if position is None:
                        continue
                    for hidden_layer in self.hidden_layers:
                        shadow_locs.add(hidden_layer * self.num_hidden_detectors + position)

            child_contributions = []
            for loc in shadow_locs:
                updated = full_syndrome.copy()
                updated[loc] ^= True
                shallow_contribution, new_critical = estimate_contribution(updated)
                if shallow_contribution < contribution or depth >= max_depth - 1:
                    child_contributions.append(shallow_contribution)
                else:
                    child_contributions.append(
                        shadow_dag_search(
                            updated,
                            contribution=shallow_contribution,
                            critical_string=new_critical,
                            depth=depth + 1,
                            max_depth=max_depth,
                        )
                    )

            best = max(child_contributions) if child_contributions else -np.inf
            return best if best > contribution else contribution

        inferred_gaps = np.zeros(partial_syndromes.shape[0], dtype=np.float64)

        for shot_idx, shot_syndrome in tqdm(
            enumerate(partial_syndromes),
            total=partial_syndromes.shape[0],
            disable=kwargs.get("disable_bar", True),
        ):
            norm_weights = []
            err_contributions = []

            for assumed_logical in [True, False]:
                weight_0, weight_other_0, edges_0 = self.assume_logical(
                    shot_syndrome.reshape(1, -1), logical=assumed_logical,
                )
                weight = -1 * weight_0[0]
                gap = np.abs(weight_other_0[0] - weight_0[0])
                norm_weights.append(weight)
                err_contributions.append(weight - gap)

                assumption_syndrome = self.infer_full_syndrome(
                    edges_0, shot_syndrome.reshape(1, -1)
                )[0]
                shadow_contribution = shadow_dag_search(
                    assumption_syndrome, max_depth=kwargs.get("max_depth", 3)
                )
                err_contributions.append(shadow_contribution)

            combined_contribution = spc.logsumexp(np.array(err_contributions))
            combined_prob = spc.logsumexp(np.array(norm_weights))

            if kwargs.get("verbose", False):
                print(f"COMBINED PROB: {combined_prob * 10 / np.log(10):.3f} dB")

            inferred_gaps[shot_idx] = combined_prob - combined_contribution

        return {"inferred_gaps": inferred_gaps}

    def double_graph_pg(
        self, partial_syndromes: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Estimate the partial gap using the double-graph method.

        Only supported for symmetric hiding [0, num_layers-1]. Combines three
        evidence sources: assume-logical-0, assume-logical-1, and the doubled
        partial graph, then aggregates via logsumexp.

        Returns:
            {
                "partial_gaps":     gap including double-graph term,
                "partial_gaps_mlb": gap from assume-logical terms only,
            }
        """
        if not self._is_symmetric_hiding():
            raise NotImplementedError(
                f"double_graph_pg requires symmetric hiding [0, {self.num_layers - 1}]. "
                f"Got: {self.hidden_layers}"
            )
        if self.double_matcher is None:
            raise ValueError("double_matcher not initialized.")

        ps = partial_syndromes.copy()

        weight_0_main, weight_0_other, _ = self.assume_logical(ps, logical=False)
        weight_1_main, weight_1_other, _ = self.assume_logical(ps, logical=True)

        ps[:, -1] = 0
        doubled = np.hstack((ps, ps))
        doubled[:, -1] = 1
        double_boundary, double_weight = self.double_matcher.decode_batch(
            doubled, return_weights=True
        )

        double_implied_full = self.infer_full_syndrome(double_boundary, ps)
        double_implied_full[:, -1] = 0
        _, double_w0 = self.full_matcher.decode_batch(double_implied_full, return_weights=True)
        double_implied_full[:, -1] = 1
        _, double_w1 = self.full_matcher.decode_batch(double_implied_full, return_weights=True)

        max_weights = [
            np.maximum(weight_0_main, weight_0_other),
            np.maximum(weight_1_main, weight_1_other),
            0.5 * double_weight,
        ]
        prob_weights = [
            np.logaddexp(-weight_0_main, -weight_0_other),
            np.logaddexp(-weight_1_main, -weight_1_other),
        ]

        partial_gaps = spc.logsumexp(
            np.array([-max_weights[i] for i in range(3)]), axis=0
        ) - spc.logsumexp(np.array(prob_weights), axis=0)

        partial_gaps_mlb = spc.logsumexp(
            np.array([-max_weights[i] for i in range(2)]), axis=0
        ) - spc.logsumexp(np.array(prob_weights), axis=0)

        return {"partial_gaps": partial_gaps, "partial_gaps_mlb": partial_gaps_mlb}

    def get_gaps_exhaustive(self, full_syndromes: np.ndarray) -> Dict[str, Any]:
        """
        Exhaustively marginalise over all 2^num_hidden_detectors hidden-layer
        configurations and compute the exact partial gap.

        Also returns an efficient two-term approximation (efficient_partial_gaps)
        using only the MLS and loop configurations.

        Returns:
            {
                "full_gaps":              full matching gap per shot,
                "partial_gaps":           exact exhaustive partial gap,
                "efficient_partial_gaps": two-term approximation,
            }
        """
        results: Dict[str, Any] = {}

        full_syndromes[:, -1] = 0
        _, full_weights_0 = self.full_matcher.decode_batch(
            full_syndromes, return_weights=True
        )
        full_syndromes[:, -1] = 1
        _, full_weights_1 = self.full_matcher.decode_batch(
            full_syndromes, return_weights=True
        )
        results["full_gaps"] = full_weights_1 - full_weights_0

        num_shots = full_syndromes.shape[0]
        num_configs = 2 ** self.num_hidden_detectors
        data_arr = np.zeros((num_shots, num_configs, 2), dtype=np.float64)

        for num, combo in tqdm(
            enumerate(itertools.product([False, True], repeat=self.num_hidden_detectors)),
            total=num_configs,
        ):
            full_syndromes[:, -self.num_hidden_detectors - 1:-1] = combo
            full_syndromes[:, -1] = 0
            _, w0 = self.full_matcher.decode_batch(full_syndromes, return_weights=True)
            full_syndromes[:, -1] = 1
            _, w1 = self.full_matcher.decode_batch(full_syndromes, return_weights=True)
            data_arr[:, num, 0] = w0
            data_arr[:, num, 1] = w1

        # log probability that each hidden config occurs
        prob_weights = spc.logsumexp(-data_arr, axis=2)
        # cost of a logical error given each config
        gap_weights = np.abs(data_arr[:, :, 1] - data_arr[:, :, 0])

        # exact partial gap
        results["partial_gaps"] = np.abs(
            spc.logsumexp(prob_weights - gap_weights, axis=1)
            - spc.logsumexp(prob_weights, axis=1)
        )

        # efficient two-term approximation
        rows = np.arange(num_shots)
        mls = np.argmax(prob_weights, axis=1)
        mls_loop = np.argmin(np.abs(prob_weights - gap_weights), axis=1)

        efficient_prob = spc.logsumexp(
            np.vstack([prob_weights[rows, mls], prob_weights[rows, mls_loop]]), axis=0
        )
        efficient_loop = spc.logsumexp(
            np.vstack([
                prob_weights[rows, mls] - gap_weights[rows, mls],
                prob_weights[rows, mls_loop] - gap_weights[rows, mls_loop],
            ]),
            axis=0,
        )
        results["efficient_partial_gaps"] = np.abs(efficient_prob - efficient_loop)

        return results

    def estimate_partial_gap(
        self,
        partial_syndromes: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate the partial gap from visible-layer syndromes using three boundary hypotheses.

        The three hypotheses are:
          - boundary_0: open-boundary matching assuming logical=0
          - boundary_1: open-boundary matching assuming logical=1
          - null boundary: no hidden-layer corrections

        For each, the gap contribution is computed with closed_partial and
        aggregated via logsumexp.

        Args:
            partial_syndromes: shape [shots, num_visible*num_hidden + 1].
                               Modified in-place; pass a copy if needed.

        Returns:
            Partial gap estimates, shape [shots].
        """
        partial_syndromes[:, -1] = 0
        boundary_0, partial_weights_0 = self.open_partial.decode_batch(
            partial_syndromes, return_weights=True
        )
        boundary_size = boundary_0.shape[1]

        partial_syndromes[:, -1] = 1
        boundary_1, partial_weights_1 = self.open_partial.decode_batch(
            partial_syndromes, return_weights=True
        )

        # Hypothesis: boundary_0
        partial_syndromes[:, :boundary_size] ^= boundary_0
        _, partial_weights_other_0 = self.closed_partial.decode_batch(
            partial_syndromes, return_weights=True
        )

        # Hypothesis: boundary_1
        partial_syndromes[:, :boundary_size] ^= boundary_0 ^ boundary_1
        partial_syndromes[:, -1] = 0
        _, partial_weights_other_1 = self.closed_partial.decode_batch(
            partial_syndromes, return_weights=True
        )

        boundary_weights_0 = self.get_boundary_weight(self.open_partial, boundary_0)
        boundary_weights_1 = self.get_boundary_weight(self.open_partial, boundary_1)
        partial_weights_other_0 += boundary_weights_0
        partial_weights_other_1 += boundary_weights_1

        # Hypothesis: null boundary
        partial_syndromes[:, :boundary_size] ^= boundary_1
        _, partial_weights_null_0 = self.closed_partial.decode_batch(
            partial_syndromes, return_weights=True
        )
        partial_syndromes[:, -1] = 1
        _, partial_weights_null_1 = self.closed_partial.decode_batch(
            partial_syndromes, return_weights=True
        )

        gap_0 = partial_weights_other_0 - partial_weights_0
        gap_1 = partial_weights_1 - partial_weights_other_1
        gap_null = partial_weights_null_1 - partial_weights_null_0

        log_prob_0 = np.logaddexp(0, partial_weights_0 - partial_weights_other_0)
        log_prob_1 = np.logaddexp(
            partial_weights_0 - partial_weights_1,
            partial_weights_0 - partial_weights_other_1,
        )
        log_prob_null = np.logaddexp(
            partial_weights_0 - partial_weights_null_0,
            partial_weights_0 - partial_weights_null_1,
        )

        log_prob_loop_0 = log_prob_0 - np.abs(gap_0)
        log_prob_loop_1 = log_prob_1 - np.abs(gap_1)
        log_prob_loop_null = log_prob_null - np.abs(gap_null)

        return np.logaddexp.reduce(
            [log_prob_loop_0, log_prob_loop_1, log_prob_loop_null]
        ) - np.logaddexp.reduce([log_prob_0, log_prob_1, log_prob_null])

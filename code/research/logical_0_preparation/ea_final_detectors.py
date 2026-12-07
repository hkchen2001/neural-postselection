"""EA search over final-layer detector configurations for logical |0> preparation.

Estimates the partial gap Gp = W_hard - W_free_top, where:
  W_hard     = min_h max(W_0(h), W_1(h))  — EA search (most likely confusing error)
  W_free_top = max(min_h W_0, min_h W_1)  — free-top MWPM (most likely error overall)

Gp is the log-likelihood ratio between the most likely logically-confusing
error and the most likely error. Large Gp = reliable decoding.

Usage:
    conda run -n UF_BP python ea_final_detectors.py -d 5 -p 0.02 -q 0.02 --shots 50
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from logical_zero_surface_code import (
    PreparationCode,
    build_free_top_matching,
    build_logical_zero_preparation,
    compute_gap_for_final_detectors,
    final_detector_indices,
    free_top_four_sector_mwpm,
    sample_matching_scenario,
)


class FinalDetectorEA:
    """EA for searching final-layer detector configurations.

    Search space: binary vector of length num_checks = (d-1)*d.
    Fitness: -max(W_0, W_1) via decode_with_logical_node_parity.
    The detector layer has natural 2D structure: (d-1) rows x d columns.

    Args:
        code: PreparationCode built with add_logical_node=True.
        base_syndrome: Full detector syndrome with the final layer zeroed out.
                       The EA fills in the final layer with each candidate.
        n_pop: Population size.
        n_elite: Number of elite individuals carried forward.
        p_cross: Crossover probability.
        p_mut: Mutation probability.
        k_max: Max mutation operations per individual.
        g_max: Max generations.
        t_stall: Early stopping after this many stalled generations.
        seed: RNG seed.
    """

    def __init__(
        self,
        code: PreparationCode,
        base_syndrome: np.ndarray,
        n_pop: int = 200,
        n_elite: int = 40,
        p_cross: float = 0.7,
        p_mut: float = 0.9,
        k_max: int = 3,
        g_max: int = 100,
        t_stall: int = 30,
        seed: int | None = None,
    ):
        if code.logical_node is None:
            raise ValueError("code must be built with add_logical_node=True")
        if n_pop < 1:
            raise ValueError("n_pop must be at least 1")
        if not 0 <= n_elite <= n_pop:
            raise ValueError("n_elite must satisfy 0 <= n_elite <= n_pop")
        if n_pop < 3 and n_elite < n_pop:
            raise ValueError("n_pop must be at least 3 when non-elite offspring are generated")
        if k_max < 1:
            raise ValueError("k_max must be at least 1")
        if g_max < 0:
            raise ValueError("g_max must be non-negative")
        if t_stall < 1:
            raise ValueError("t_stall must be at least 1")

        self.code = code
        self.n_bits = code.num_checks  # (d-1)*d
        self.n_rows = code.distance - 1
        self.n_cols = code.distance

        # Zero out the final layer in the base syndrome
        self.base_syndrome = np.asarray(base_syndrome, dtype=np.uint8).ravel().copy()
        if self.base_syndrome.size != code.num_detectors:
            raise ValueError(
                f"base_syndrome has length {self.base_syndrome.size}, "
                f"expected {code.num_detectors}",
            )
        self.base_syndrome[final_detector_indices(code)] = 0

        self.n_pop = n_pop
        self.n_elite = n_elite
        self.p_cross = p_cross
        self.p_mut = p_mut
        self.k_max = k_max
        self.g_max = g_max
        self.t_stall = t_stall
        self.rng = np.random.default_rng(seed)

    def evaluate_one(self, candidate: np.ndarray) -> float:
        """Fitness for a single candidate: -max(W_0, W_1)."""
        result = compute_gap_for_final_detectors(
            self.code, candidate, self.base_syndrome,
        )
        return -max(float(result["w_even"]), float(result["w_odd"]))

    def evaluate_population(self, pop: list[np.ndarray]) -> np.ndarray:
        return np.array([self.evaluate_one(e) for e in pop])

    def initialize(self) -> list[np.ndarray]:
        """Initial population: all-zeros + sparse random."""
        pop = [np.zeros(self.n_bits, dtype=np.uint8)]
        for _ in range(self.n_pop - 1):
            e = np.zeros(self.n_bits, dtype=np.uint8)
            n_flips = self.rng.integers(0, max(4, self.n_bits // 5))
            if n_flips > 0:
                pos = self.rng.choice(
                    self.n_bits, size=min(n_flips, self.n_bits), replace=False,
                )
                e[pos] = 1
            pop.append(e)
        return pop

    def tournament_select(
        self, pop: list[np.ndarray], fitnesses: np.ndarray, size: int = 3,
    ) -> np.ndarray:
        idx = self.rng.choice(len(pop), size=size, replace=False)
        best = idx[np.argmax(fitnesses[idx])]
        return pop[best].copy()

    def strip_crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """2D strip crossover: random horizontal or vertical cuts."""
        child = a.copy()
        if self.rng.random() < 0.5:
            # Horizontal strips (cut along rows)
            if self.n_rows >= 3:
                cuts = sorted(
                    self.rng.choice(range(1, self.n_rows), size=2, replace=False),
                )
            else:
                cuts = [1, max(2, self.n_rows)]
            assign = [self.rng.integers(2) for _ in range(3)]
            for row in range(self.n_rows):
                strip = 0 if row < cuts[0] else (1 if row < cuts[1] else 2)
                parent = a if assign[strip] == 0 else b
                for col in range(self.n_cols):
                    i = row * self.n_cols + col
                    child[i] = parent[i]
        else:
            # Vertical strips (cut along columns)
            if self.n_cols >= 3:
                cuts = sorted(
                    self.rng.choice(range(1, self.n_cols), size=2, replace=False),
                )
            else:
                cuts = [1, max(2, self.n_cols)]
            assign = [self.rng.integers(2) for _ in range(3)]
            for row in range(self.n_rows):
                for col in range(self.n_cols):
                    i = row * self.n_cols + col
                    strip = 0 if col < cuts[0] else (1 if col < cuts[1] else 2)
                    parent = a if assign[strip] == 0 else b
                    child[i] = parent[i]
        return child

    def mutate(self, child: np.ndarray) -> None:
        """Apply up to k_max mutations: single toggle, rectangular patch, or neighbor repair."""
        k = self.rng.integers(1, self.k_max + 1)
        for _ in range(k):
            r = self.rng.random()
            if r < 0.25:
                # Single toggle
                i = self.rng.integers(self.n_bits)
                child[i] ^= 1
            elif r < 0.80:
                # Rectangular patch mutation
                h = max(1, self.rng.integers(1, max(2, self.n_rows // 2)))
                w = max(1, self.rng.integers(1, max(2, self.n_cols // 2)))
                r0 = self.rng.integers(0, self.n_rows - h + 1)
                c0 = self.rng.integers(0, self.n_cols - w + 1)
                for dr in range(h):
                    for dc in range(w):
                        i = (r0 + dr) * self.n_cols + (c0 + dc)
                        child[i] ^= 1
            else:
                # Neighbor repair: toggle 1-2 bits near a random position
                row = self.rng.integers(self.n_rows)
                col = self.rng.integers(self.n_cols)
                for _ in range(self.rng.integers(1, 3)):
                    dr = self.rng.integers(-1, 2)
                    dc = self.rng.integers(-1, 2)
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < self.n_rows and 0 <= nc < self.n_cols:
                        i = nr * self.n_cols + nc
                        child[i] ^= 1

    def run(self, verbose: bool = False) -> tuple[np.ndarray, float, list[float]]:
        """Run the EA.

        Returns:
            best_config: Best final detector layer found.
            best_max_w: max(W_0, W_1) at best config (positive, lower is better).
            history: Best fitness per generation.
        """
        pop = self.initialize()
        fitnesses = self.evaluate_population(pop)

        best_fitness = np.max(fitnesses)
        best_e = pop[np.argmax(fitnesses)].copy()
        stall = 0
        history = [best_fitness]

        for g in range(self.g_max):
            order = np.argsort(fitnesses)[::-1]
            pop = [pop[i] for i in order]
            fitnesses = fitnesses[order]

            new_pop = [pop[i].copy() for i in range(self.n_elite)]

            while len(new_pop) < self.n_pop:
                if self.rng.random() < self.p_cross:
                    a = self.tournament_select(pop, fitnesses)
                    b = self.tournament_select(pop, fitnesses)
                    child = self.strip_crossover(a, b)
                else:
                    child = self.tournament_select(pop, fitnesses)

                if self.rng.random() < self.p_mut:
                    self.mutate(child)
                new_pop.append(child)

            pop = new_pop
            fitnesses = self.evaluate_population(pop)

            gen_best = np.max(fitnesses)
            if gen_best > best_fitness:
                best_fitness = gen_best
                best_e = pop[np.argmax(fitnesses)].copy()
                stall = 0
            else:
                stall += 1

            history.append(best_fitness)

            if verbose and (g % 10 == 0 or stall == 0):
                print(f"  gen {g:4d}: best_max_w={-best_fitness:.4f} stall={stall}")

            if stall >= self.t_stall:
                if verbose:
                    print(f"  Stalled at gen {g}")
                break

        return best_e, -best_fitness, history


def exhaustive_search(
    code: PreparationCode,
    base_syndrome: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Brute-force search: min_h max(W_0(h), W_1(h)) over all 2^num_checks configs.

    Returns (best_max_w, best_config).
    """
    base = np.asarray(base_syndrome, dtype=np.uint8).ravel().copy()
    base[final_detector_indices(code)] = 0

    best_max_w = float("inf")
    best_config = None

    for bits in itertools.product([0, 1], repeat=code.num_checks):
        candidate = np.array(bits, dtype=np.uint8)
        result = compute_gap_for_final_detectors(code, candidate, base)
        max_w = max(float(result["w_even"]), float(result["w_odd"]))
        if max_w < best_max_w:
            best_max_w = max_w
            best_config = candidate.copy()

    return best_max_w, best_config


def run_ea_benchmark(
    distance: int,
    p: float = 0.001,
    q: float = 0.001,
    rounds: int | None = None,
    n_shots: int = 50,
    n_pop: int = 200,
    n_elite: int | None = None,
    g_max: int = 100,
    t_stall: int = 30,
    seed: int = 0,
    verbose: bool = False,
) -> dict:
    """Run EA on sampled shots, with exhaustive ground truth for small d.

    For all d, also reports the free-top MWPM lower bound as reference.
    The free-top computes max(min_h W_0(h), min_h W_1(h)) which is a lower
    bound on min_h max(W_0(h), W_1(h)).

    Returns dict with per-shot results and summary statistics.
    """
    if n_shots < 1:
        raise ValueError("n_shots must be at least 1")
    if n_elite is None:
        n_elite = min(40, n_pop)
    if rounds is None:
        rounds = distance
    num_checks = (distance - 1) * distance
    do_exhaustive = num_checks <= 16  # feasible up to 2^16 = 65536

    code = build_logical_zero_preparation(
        distance=distance, rounds=rounds, p=p, q=q, add_logical_node=True,
    )
    free_top = build_free_top_matching(
        distance=distance, rounds=rounds, p=p, q=q,
    )

    ea_max_ws = np.zeros(n_shots)
    ft_max_ws = np.zeros(n_shots)
    exh_max_ws = np.zeros(n_shots) if do_exhaustive else None
    ea_gens = np.zeros(n_shots, dtype=int)
    ea_times = np.zeros(n_shots)

    print(f"d={distance}, p={p}, q={q}, rounds={rounds}, "
          f"checks={num_checks}, search=2^{num_checks}")
    print(
        f"n_pop={n_pop}, n_elite={n_elite}, "
        f"g_max={g_max}, t_stall={t_stall}, shots={n_shots}",
    )
    if do_exhaustive:
        print(f"exhaustive search enabled (2^{num_checks} = {2**num_checks})")

    header = f"{'shot':>5s}  {'W_hard':>9s}"
    if do_exhaustive:
        header += f"  {'exact':>9s}  {'match':>5s}"
    header += f"  {'W_ft':>9s}  {'Gp':>9s}  {'gens':>4s}  {'t_ea':>6s}"
    print(header)

    match_count = 0

    for i in range(n_shots):
        shot_seed = seed + i

        scenario = sample_matching_scenario(
            distance=distance, rounds=rounds, p=p, q=q, seed=shot_seed,
        )
        base_syndrome = scenario.real_detector_syndrome.copy()

        # --- Free-top MWPM (lower bound) ---
        ft_result = free_top_four_sector_mwpm(free_top, base_syndrome)
        ft_logical0_w = float(ft_result["logical0_weight"])
        ft_logical1_w = float(ft_result["logical1_weight"])
        ft_max_w = max(ft_logical0_w, ft_logical1_w)
        ft_max_ws[i] = ft_max_w

        # --- Exhaustive search (ground truth, small d) ---
        if do_exhaustive:
            exh_max_w, _ = exhaustive_search(code, base_syndrome)
            exh_max_ws[i] = exh_max_w

        # --- EA search ---
        t0 = time.time()
        ea = FinalDetectorEA(
            code=code,
            base_syndrome=base_syndrome,
            n_pop=n_pop,
            n_elite=n_elite,
            g_max=g_max,
            t_stall=t_stall,
            seed=shot_seed,
        )
        best_config, ea_max_w, history = ea.run(verbose=verbose)
        ea_time = time.time() - t0
        ea_max_ws[i] = ea_max_w
        ea_gens[i] = len(history) - 1
        ea_times[i] = ea_time

        gp = ea_max_w - ft_max_w

        line = f"{i:5d}  {ea_max_w:9.4f}"
        if do_exhaustive:
            matched = abs(ea_max_w - exh_max_ws[i]) < 1e-6
            if matched:
                match_count += 1
            line += f"  {exh_max_ws[i]:9.4f}  {'YES' if matched else ' NO':>5s}"
        line += f"  {ft_max_w:9.4f}  {gp:9.4f}  {ea_gens[i]:4d}  {ea_time:5.2f}s"
        print(line)

    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY  d={distance}, p={p}, q={q}, {n_shots} shots")
    print(f"{'='*60}")

    if do_exhaustive:
        print(f"  EA vs exhaustive match rate: "
              f"{match_count}/{n_shots} = {match_count/n_shots:.1%}")
        excess = ea_max_ws - exh_max_ws
        n_worse = int(np.sum(excess > 1e-6))
        if n_worse > 0:
            print(f"  EA suboptimal: {n_worse} shots, "
                  f"mean excess={excess[excess > 1e-6].mean():.4f}")
        else:
            print(f"  EA matches exhaustive on all shots")

    print(f"  EA convergence gens: "
          f"mean={ea_gens.mean():.1f} median={np.median(ea_gens):.0f} "
          f"max={ea_gens.max()} p90={np.percentile(ea_gens, 90):.0f}")
    print(f"  EA time/shot:  mean={ea_times.mean():.3f}s")

    gp = ea_max_ws - ft_max_ws
    print(f"  Partial gap Gp: "
          f"mean={gp.mean():.4f} median={np.median(gp):.4f} "
          f"min={gp.min():.4f} max={gp.max():.4f}")

    return {
        "ea_max_ws": ea_max_ws,
        "ft_max_ws": ft_max_ws,
        "gp": gp,
        "exh_max_ws": exh_max_ws,
        "ea_gens": ea_gens,
        "ea_times": ea_times,
        "match_count": match_count if do_exhaustive else None,
        "n_shots": n_shots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EA search over final-layer detectors for min_h max(W_0, W_1).",
    )
    parser.add_argument("-d", "--distance", type=int, default=3)
    parser.add_argument("-r", "--rounds", type=int, default=None)
    parser.add_argument("-p", type=float, default=0.02, help="data bit-flip rate")
    parser.add_argument("-q", type=float, default=0.02, help="measurement error rate")
    parser.add_argument("--shots", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-pop", type=int, default=200)
    parser.add_argument("--n-elite", type=int, default=None)
    parser.add_argument("--g-max", type=int, default=100)
    parser.add_argument("--t-stall", type=int, default=30)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    run_ea_benchmark(
        distance=args.distance,
        p=args.p,
        q=args.q,
        rounds=args.rounds,
        n_shots=args.shots,
        n_pop=args.n_pop,
        n_elite=args.n_elite,
        g_max=args.g_max,
        t_stall=args.t_stall,
        seed=args.seed,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()

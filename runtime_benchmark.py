"""
Runtime and operation-count comparison of the decoders.

Two emission modes are timed:
- "full": emissions are evaluated inside each decoder (truncated-normal pdfs, as in the sweep).
- "precomputed": emissions come from a table built beforehand, so the time is the decoder's
  own work (argmax / dynamic programming) only.
Viterbi is run both banded (|N(j)| <= 3, O(TF)) and dense (all F predecessors, O(TF^2)).
Wall-clock time is reported alongside exact operation counts; the counts, not the timings,
are what the asymptotic claims rest on.
"""

import csv
import time
from pathlib import Path

from hmm_model import (
    greedy_constrained,
    naive_snap,
    posterior_decode,
    viterbi_decode,
    with_precomputed_emissions,
)
from sim_config import RUNTIME_CSV_PATH
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator

BENCH_FLOOR_COUNTS = [3, 8, 16, 32, 64]
BENCH_TRIP_LENGTHS = [50, 100, 200, 400]
BENCH_SEED = 42
MIN_REPEATS = 3
TIME_BUDGET_S = 0.05  # keep repeating a measurement until it has run at least this long

RUNTIME_FIELDS = [
    "Floor_Count",
    "Trip_Length",
    "Emission_Mode",
    "Naive_ms",
    "Greedy_ms",
    "Viterbi_ms",
    "Viterbi_Dense_ms",
    "Posterior_ms",
    "Viterbi_over_Naive",
    "Dense_over_Banded",
    "Emission_Evals",
    "Banded_Transition_Checks",
    "Dense_Transition_Checks",
]

DECODERS = {
    "Naive_ms": naive_snap,
    "Greedy_ms": greedy_constrained,
    "Viterbi_ms": lambda h, o: viterbi_decode(h, o),
    "Viterbi_Dense_ms": lambda h, o: viterbi_decode(h, o, dense=True),
    "Posterior_ms": posterior_decode,
}


def _time_decode(fn, hmm, observations):
    """Best-of-several mean time per call in ms (min over batches reduces OS noise)."""
    best = float("inf")
    for _ in range(MIN_REPEATS):
        reps = 0
        start = time.perf_counter()
        while True:
            fn(hmm, observations)
            reps += 1
            elapsed = time.perf_counter() - start
            if elapsed >= TIME_BUDGET_S:
                break
        best = min(best, elapsed * 1000.0 / reps)
    return best


def run_runtime_benchmark(csv_path=None, floor_counts=None, trip_lengths=None, random_seed=BENCH_SEED):
    csv_path = Path(csv_path) if csv_path else RUNTIME_CSV_PATH
    floor_counts = floor_counts or BENCH_FLOOR_COUNTS
    trip_lengths = trip_lengths or BENCH_TRIP_LENGTHS
    rows = []

    print("=" * 60)
    print("RUNTIME BENCHMARK (naive, greedy, Viterbi banded/dense, posterior)")
    print("=" * 60)

    for f_idx, F in enumerate(floor_counts):
        for t_idx, T in enumerate(trip_lengths):
            seed_sweep_trial(random_seed, f_idx * 100 + t_idx, 0)
            sim = GarageSimulator(num_floors=F)
            hmm = sim.create_hmm_model(noise_level="medium")
            _, observations = sim.generate_trip(T, gps_dropout_prob=0.2, noise_level="medium")

            banded, dense = {}, {}
            viterbi_decode(hmm, observations, stats=banded)
            viterbi_decode(hmm, observations, dense=True, stats=dense)

            pre_hmm, keys = with_precomputed_emissions(hmm, observations)
            for mode, (h, o) in (("full", (hmm, observations)), ("precomputed", (pre_hmm, keys))):
                row = {"Floor_Count": F, "Trip_Length": T, "Emission_Mode": mode}
                for col, fn in DECODERS.items():
                    row[col] = round(_time_decode(fn, h, o), 4)
                row["Viterbi_over_Naive"] = round(row["Viterbi_ms"] / row["Naive_ms"], 3)
                row["Dense_over_Banded"] = round(row["Viterbi_Dense_ms"] / row["Viterbi_ms"], 3)
                row["Emission_Evals"] = banded["emission_evals"]
                row["Banded_Transition_Checks"] = banded["transition_checks"]
                row["Dense_Transition_Checks"] = dense["transition_checks"]
                rows.append(row)
                print(
                    f"F={F:>3}, T={T:>3} [{mode:>11}]: naive {row['Naive_ms']:.3f} ms | "
                    f"viterbi {row['Viterbi_ms']:.3f} ms (x{row['Viterbi_over_Naive']:.2f}) | "
                    f"dense {row['Viterbi_Dense_ms']:.3f} ms (x{row['Dense_over_Banded']:.2f} banded)"
                )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNTIME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n>>> Runtime results written to {csv_path}\n")
    return rows


if __name__ == "__main__":
    run_runtime_benchmark()

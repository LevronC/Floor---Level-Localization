"""Wall-clock comparison of Viterbi vs naive snap decoding."""

import csv
import time
from pathlib import Path

from hmm_model import naive_snap, viterbi_decode
from sim_config import RUNTIME_CSV_PATH, SWEEP_FLOOR_COUNTS, SWEEP_TRIP_LENGTHS
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator

RUNTIME_FIELDS = [
    "Floor_Count",
    "Trip_Length",
    "Trials",
    "Naive_ms_per_trip",
    "Viterbi_ms_per_trip",
    "Viterbi_over_Naive",
]
BENCH_TRIALS = 200
BENCH_SEED = 42


def _time_decode(fn, hmm, observations, trials):
    start = time.perf_counter()
    for _ in range(trials):
        fn(hmm, observations)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / trials


def run_runtime_benchmark(csv_path=None, trials=BENCH_TRIALS, random_seed=BENCH_SEED):
    csv_path = Path(csv_path) if csv_path else RUNTIME_CSV_PATH
    rows = []

    print("=" * 60)
    print("RUNTIME BENCHMARK (Viterbi vs Naive Snap)")
    print("=" * 60)
    print(f"{trials} decode repetitions per (F, T) using one fixed observation sequence\n")

    for f_idx, F in enumerate(SWEEP_FLOOR_COUNTS):
        for t_idx, T in enumerate(SWEEP_TRIP_LENGTHS):
            seed_sweep_trial(random_seed, f_idx * 100 + t_idx, 0)
            sim = GarageSimulator(num_floors=F)
            hmm = sim.create_hmm_model(noise_level="medium")
            _, observations = sim.generate_trip(T, gps_dropout_prob=0.2, noise_level="medium")

            naive_ms = _time_decode(naive_snap, hmm, observations, trials)
            viterbi_ms = _time_decode(
                lambda h, o: viterbi_decode(h, o), hmm, observations, trials
            )
            ratio = viterbi_ms / naive_ms if naive_ms > 0 else float("inf")

            rows.append(
                {
                    "Floor_Count": F,
                    "Trip_Length": T,
                    "Trials": trials,
                    "Naive_ms_per_trip": round(naive_ms, 4),
                    "Viterbi_ms_per_trip": round(viterbi_ms, 4),
                    "Viterbi_over_Naive": round(ratio, 4),
                }
            )
            print(
                f"F={F}, T={T}: naive {naive_ms:.4f} ms | viterbi {viterbi_ms:.4f} ms "
                f"(×{ratio:.2f})"
            )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNTIME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n>>> Runtime results written to {csv_path}\n")
    return rows

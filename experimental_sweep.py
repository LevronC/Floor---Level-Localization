import csv
import math
from pathlib import Path

from hmm_model import (
    greedy_constrained,
    naive_snap,
    posterior_decode,
    viterbi_decode,
    with_precomputed_emissions,
)
from sim_config import CSV_FIELDS, DEFAULT_CSV_PATH, sweep_cells
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator, calculate_metrics
from sweep_report import print_sweep_summary

DECODERS = {
    "Vit": lambda h, o: viterbi_decode(h, o)[0],
    "Naive": naive_snap,
    "Greedy": greedy_constrained,
    "Post": posterior_decode,
}


def illegal_jumps(path):
    """Number of steps where the decoded floor changes by more than one level."""
    return sum(1 for t in range(1, len(path)) if abs(path[t] - path[t - 1]) > 1)


def sample_std(samples):
    if len(samples) < 2:
        return 0.0
    mean = sum(samples) / len(samples)
    var = sum((x - mean) ** 2 for x in samples) / (len(samples) - 1)
    return math.sqrt(var)


def decode_trip(hmm, observations):
    """Runs every decoder on one trip, sharing a single emission-evaluation pass."""
    hmm2, keys = with_precomputed_emissions(hmm, observations)
    return {name: fn(hmm2, keys) for name, fn in DECODERS.items()}


def _average_metrics(num_simulations, sim, hmm, trip_length, p_drop, dropout_duration, noise, base_seed, cell_index):
    acc = {name: [] for name in DECODERS}
    match_sum = {name: 0.0 for name in DECODERS}
    valid_sum = {name: 0.0 for name in DECODERS}
    jumps_sum = {name: 0 for name in DECODERS}
    dropout_steps = 0

    for trial in range(num_simulations):
        seed_sweep_trial(base_seed, cell_index, trial)
        true_path, observations = sim.generate_trip(
            trip_length,
            gps_dropout_prob=p_drop,
            noise_level=noise,
            gps_dropout_duration=dropout_duration,
        )
        dropout_steps += sum(1 for o in observations if o[3])
        for name, path in decode_trip(hmm, observations).items():
            a, m, v = calculate_metrics(true_path, path)
            acc[name].append(a)
            match_sum[name] += m
            valid_sum[name] += v
            jumps_sum[name] += illegal_jumps(path)

    n = num_simulations
    mean_acc = {name: sum(samples) / n for name, samples in acc.items()}
    steps = n * max(trip_length - 1, 1)

    return {
        "Vit_Timestep_Acc": mean_acc["Vit"],
        "Vit_Seq_Match": match_sum["Vit"] / n,
        "Vit_Phys_Valid": valid_sum["Vit"] / n,
        "Naive_Timestep_Acc": mean_acc["Naive"],
        "Naive_Seq_Match": match_sum["Naive"] / n,
        "Naive_Phys_Valid": valid_sum["Naive"] / n,
        "Accuracy_Diff_Pct": (mean_acc["Vit"] - mean_acc["Naive"]) * 100.0,
        "Vit_Timestep_Std": sample_std(acc["Vit"]),
        "Naive_Timestep_Std": sample_std(acc["Naive"]),
        "Trials": n,
        "Greedy_Timestep_Acc": mean_acc["Greedy"],
        "Greedy_Timestep_Std": sample_std(acc["Greedy"]),
        "Post_Timestep_Acc": mean_acc["Post"],
        "Post_Timestep_Std": sample_std(acc["Post"]),
        "Post_Phys_Valid": valid_sum["Post"] / n,
        "Naive_Illegal_Jumps_Per_100": 100.0 * jumps_sum["Naive"] / steps,
        "Post_Illegal_Jumps_Per_100": 100.0 * jumps_sum["Post"] / steps,
        "Effective_Dropout_Frac": dropout_steps / (n * trip_length),
    }


def run_experimental_sweep(num_simulations=50, csv_path=None, random_seed=42):
    """Sweep parameters; optional random_seed makes Monte Carlo trials reproducible."""
    csv_path = Path(csv_path) if csv_path else DEFAULT_CSV_PATH

    print("=" * 60)
    print("RUNNING MULTI-PARAMETER EXPERIMENTAL SWEEP")
    print("=" * 60)
    print(f"Running {num_simulations} simulation trials for each parameter combination...")
    if random_seed is not None:
        print(f"Random seed: {random_seed} (per-cell/trial derivation via sim_rng.py)")

    results = []
    cells = sweep_cells()
    total_runs = len(cells)
    print(f"Total parameter combinations to evaluate: {total_runs}")

    for cell_index, (F, T, p_drop, dropout_duration, noise) in enumerate(cells):
        sim = GarageSimulator(num_floors=F)
        hmm = sim.create_hmm_model(noise_level=noise)
        metrics = _average_metrics(
            num_simulations,
            sim,
            hmm,
            T,
            p_drop,
            dropout_duration,
            noise,
            random_seed,
            cell_index,
        )
        results.append(
            {
                "Floor_Count": F,
                "Trip_Length": T,
                "GPS_Dropout_Rate": p_drop,
                "GPS_Dropout_Duration": dropout_duration,
                "Noise_Level": noise,
                **metrics,
            }
        )
        completed_runs = cell_index + 1
        if completed_runs % 20 == 0 or completed_runs == total_runs:
            print(f" Progress: {completed_runs}/{total_runs} combinations completed...")

    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n>>> SUCCESS: Full sweep results written to {csv_path}\n")
    except OSError as e:
        print(f"Error saving CSV: {e}")

    print_sweep_summary(results)

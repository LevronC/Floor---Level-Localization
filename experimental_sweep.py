import csv
import math
from pathlib import Path

from hmm_model import naive_snap, viterbi_decode
from sim_config import (
    CSV_FIELDS,
    DEFAULT_CSV_PATH,
    SWEEP_DROPOUT_DURATIONS,
    SWEEP_DROPOUT_RATES,
    SWEEP_FLOOR_COUNTS,
    SWEEP_NOISE_LEVELS,
    SWEEP_TRIP_LENGTHS,
    sweep_grid_size,
)
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator, calculate_metrics
from sweep_report import print_sweep_summary


def _trial_metrics(sim, hmm, trip_length, p_drop, dropout_duration, noise):
    true_path, observations = sim.generate_trip(
        trip_length,
        gps_dropout_prob=p_drop,
        noise_level=noise,
        gps_dropout_duration=dropout_duration,
    )
    viterbi_path, _, _ = viterbi_decode(hmm, observations)
    naive_path = naive_snap(hmm, observations)
    v = calculate_metrics(true_path, viterbi_path)
    n = calculate_metrics(true_path, naive_path)
    return v[0], n[0], v[1], v[2], n[1], n[2]


def _average_metrics(num_simulations, sim, hmm, trip_length, p_drop, dropout_duration, noise, base_seed, cell_index):
    vit_acc_samples, naive_acc_samples = [], []
    vit_match_sum = vit_valid_sum = 0.0
    naive_match_sum = naive_valid_sum = 0.0

    for trial in range(num_simulations):
        seed_sweep_trial(base_seed, cell_index, trial)
        v_acc, n_acc, v_match, v_valid, n_match, n_valid = _trial_metrics(
            sim, hmm, trip_length, p_drop, dropout_duration, noise
        )
        vit_acc_samples.append(v_acc)
        naive_acc_samples.append(n_acc)
        vit_match_sum += v_match
        vit_valid_sum += v_valid
        naive_match_sum += n_match
        naive_valid_sum += n_valid

    n = num_simulations
    v_acc_avg = sum(vit_acc_samples) / n
    n_acc_avg = sum(naive_acc_samples) / n

    def sample_std(samples):
        if len(samples) < 2:
            return 0.0
        mean = sum(samples) / len(samples)
        var = sum((x - mean) ** 2 for x in samples) / (len(samples) - 1)
        return math.sqrt(var)

    return {
        "Vit_Timestep_Acc": v_acc_avg,
        "Vit_Seq_Match": vit_match_sum / n,
        "Vit_Phys_Valid": vit_valid_sum / n,
        "Naive_Timestep_Acc": n_acc_avg,
        "Naive_Seq_Match": naive_match_sum / n,
        "Naive_Phys_Valid": naive_valid_sum / n,
        "Accuracy_Diff_Pct": (v_acc_avg - n_acc_avg) * 100.0,
        "Vit_Timestep_Std": sample_std(vit_acc_samples),
        "Naive_Timestep_Std": sample_std(naive_acc_samples),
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
    total_runs = sweep_grid_size()
    completed_runs = 0
    cell_index = 0
    print(f"Total parameter combinations to evaluate: {total_runs}")

    for F in SWEEP_FLOOR_COUNTS:
        for T in SWEEP_TRIP_LENGTHS:
            for p_drop in SWEEP_DROPOUT_RATES:
                for dropout_duration in SWEEP_DROPOUT_DURATIONS:
                    for noise in SWEEP_NOISE_LEVELS:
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
                        cell_index += 1
                        completed_runs += 1
                        if completed_runs % 20 == 0 or completed_runs == total_runs:
                            print(
                                f" Progress: {completed_runs}/{total_runs} combinations completed..."
                            )

    try:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n>>> SUCCESS: Full sweep results written to {csv_path}\n")
    except OSError as e:
        print(f"Error saving CSV: {e}")

    print_sweep_summary(results)

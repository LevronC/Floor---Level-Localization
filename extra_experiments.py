"""
Targeted experiments that complement the main grid sweep (experimental_sweep.py).

1. Noise-ratio sweep   - accuracy as a continuous function of sigma_P / floor spacing.
2. Model mismatch      - decoder assumes the wrong noise level or the wrong transition matrix.
3. Floor-dwell sweep   - how "sticky" the true floor process is (how much A is worth).
4. Dropout by floor    - roof vs indoor accuracy under GPS dropout (why dropout barely moves
                         the sweep averages).
5. Pressure drift      - the barometer's reference drifts during the trip, but the decoder
                         assumes the fixed sea-level reference (a limitation of absolute-pressure
                         decoding).

Every condition decodes the same seeded trips with all four decoders (paired comparison),
and reports mean accuracy with a 95% confidence interval over trials.
"""

import csv
import math
import random

from experimental_sweep import illegal_jumps
from hmm_model import (
    greedy_constrained,
    naive_snap,
    posterior_decode,
    viterbi_decode,
    with_precomputed_emissions,
)
from sim_config import (
    DRIFT_CSV_PATH,
    DROPOUT_FLOOR_CSV_PATH,
    DWELL_CSV_PATH,
    MISMATCH_CSV_PATH,
    NOISE_LEVELS,
    NOISE_RATIO_CSV_PATH,
    noise_sigmas_for_ratio,
)
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator

EXTRA_TRIALS = 200
EXTRA_SEED = 4242
EXTRA_FLOORS = 5
EXTRA_TRIP_LENGTH = 100

NOISE_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
TRUE_STAY_PROB = 0.7
DECODER_STAY_PROBS = [1 / 3, 0.5, 0.7, 0.9, 0.98]
DWELL_STAY_PROBS = [0.5, 0.7, 0.85, 0.95, 0.99]
DROPOUT_CONDITIONS = [(0.0, 1), (0.3, 1), (0.3, 5), (0.6, 1), (0.6, 5), (1.0, 1)]
# Total pressure drift reached by the end of a trip: 0, 1/4, 1/2, 1 and 2 floors of pressure
DRIFT_TOTALS_HPA = [0.0, 0.09, 0.18, 0.36, 0.72]

DECODERS = {
    "Viterbi": lambda h, o: viterbi_decode(h, o)[0],
    "Posterior": posterior_decode,
    "Greedy": greedy_constrained,
    "Naive": naive_snap,
}


def banded_transition_matrix(num_floors, stay_prob):
    """
    Banded A with P(stay) = stay_prob. Interior floors move up twice as often as down
    (same 2:1 shape as the default simulator); end floors put all movement on their one neighbor.
    stay_prob = 1/3 on an interior floor is a uniform band (the decoder ignores dwell time).
    """
    move = 1.0 - stay_prob
    A = [[0.0] * num_floors for _ in range(num_floors)]
    for i in range(num_floors):
        A[i][i] = stay_prob
        if i == 0:
            A[i][i + 1] = move
        elif i == num_floors - 1:
            A[i][i - 1] = move
        else:
            A[i][i - 1] = move / 3.0
            A[i][i + 1] = 2.0 * move / 3.0
    return A


def ci95(samples):
    n = len(samples)
    if n < 2:
        return 0.0
    mean = sum(samples) / n
    var = sum((x - mean) ** 2 for x in samples) / (n - 1)
    return 1.96 * math.sqrt(var / n)


def run_condition(true_sim, decoder_hmm, noise, p_drop=0.3, duration=3, trials=EXTRA_TRIALS,
                  trip_length=EXTRA_TRIP_LENGTH, seed_cell=0, obs_transform=None):
    """
    Decodes `trials` seeded trips from true_sim with decoder_hmm. Trials are seeded by
    (seed_cell, trial) only, so two conditions sharing seed_cell see identical trips.
    obs_transform(obs, trial), if given, alters the readings after generation (it does not
    use the RNG, so the trips stay identical across conditions).
    Returns per-decoder accuracy lists, roof/indoor hit counts, and illegal-jump counts.
    """
    roof = true_sim.num_floors
    out = {
        name: {"acc": [], "roof_hit": 0, "indoor_hit": 0, "jumps": 0}
        for name in DECODERS
    }
    roof_steps = indoor_steps = dropout_steps = 0

    for trial in range(trials):
        seed_sweep_trial(EXTRA_SEED, seed_cell, trial)
        true_path, obs = true_sim.generate_trip(
            trip_length, gps_dropout_prob=p_drop, noise_level=noise, gps_dropout_duration=duration
        )
        if obs_transform is not None:
            obs = obs_transform(obs, trial)
        dropout_steps += sum(1 for o in obs if o[3])
        roof_steps += sum(1 for q in true_path if q == roof)
        indoor_steps += sum(1 for q in true_path if q != roof)
        hmm2, keys = with_precomputed_emissions(decoder_hmm, obs)
        for name, fn in DECODERS.items():
            path = fn(hmm2, keys)
            hits = [p == q for p, q in zip(path, true_path)]
            out[name]["acc"].append(sum(hits) / trip_length)
            out[name]["roof_hit"] += sum(h for h, q in zip(hits, true_path) if q == roof)
            out[name]["indoor_hit"] += sum(h for h, q in zip(hits, true_path) if q != roof)
            out[name]["jumps"] += illegal_jumps(path)

    out["_counts"] = {
        "roof_steps": roof_steps,
        "indoor_steps": indoor_steps,
        "dropout_frac": dropout_steps / (trials * trip_length),
        "steps": trials * (trip_length - 1),
    }
    return out


def _accuracy_columns(result):
    row = {}
    for name in DECODERS:
        acc = result[name]["acc"]
        row[f"{name}_Acc"] = round(sum(acc) / len(acc), 5)
        row[f"{name}_CI95"] = round(ci95(acc), 5)
    return row


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f">>> Wrote {path.name} ({len(rows)} rows)")


def noise_ratio_sweep():
    sim = GarageSimulator(num_floors=EXTRA_FLOORS)
    rows = []
    for k, ratio in enumerate(NOISE_RATIOS):
        sigmas = noise_sigmas_for_ratio(ratio)
        result = run_condition(sim, sim.create_hmm_model(sigmas), sigmas, seed_cell=100 + k)
        steps = result["_counts"]["steps"]
        rows.append(
            {
                "Noise_Ratio": ratio,
                "Sigma_P": round(sigmas[0], 4),
                **_accuracy_columns(result),
                "Naive_Illegal_Jumps_Per_100": round(100.0 * result["Naive"]["jumps"] / steps, 3),
                "Posterior_Illegal_Jumps_Per_100": round(
                    100.0 * result["Posterior"]["jumps"] / steps, 3
                ),
            }
        )
    _write_csv(NOISE_RATIO_CSV_PATH, rows)
    return rows


def model_mismatch():
    rows = []
    # (a) Noise mismatch: true noise vs the noise level the decoder's emissions assume.
    sim = GarageSimulator(num_floors=EXTRA_FLOORS)
    for t_idx, true_noise in enumerate(NOISE_LEVELS):
        for assumed in NOISE_LEVELS:
            result = run_condition(
                sim, sim.create_hmm_model(assumed), true_noise, seed_cell=200 + t_idx
            )
            rows.append(
                {
                    "Mismatch": "noise",
                    "True_Setting": true_noise,
                    "Decoder_Setting": assumed,
                    "Matched": true_noise == assumed,
                    **_accuracy_columns(result),
                }
            )
    # (b) Transition mismatch: true P(stay) = 0.7, decoder assumes another P(stay).
    true_sim = GarageSimulator(
        num_floors=EXTRA_FLOORS, A=banded_transition_matrix(EXTRA_FLOORS, TRUE_STAY_PROB)
    )
    for noise in ("medium", "high"):
        for stay in DECODER_STAY_PROBS:
            dec_sim = GarageSimulator(
                num_floors=EXTRA_FLOORS, A=banded_transition_matrix(EXTRA_FLOORS, stay)
            )
            result = run_condition(
                true_sim, dec_sim.create_hmm_model(noise), noise,
                seed_cell=300 + NOISE_LEVELS.index(noise),
            )
            rows.append(
                {
                    "Mismatch": f"transition ({noise} noise)",
                    "True_Setting": f"stay={TRUE_STAY_PROB}",
                    "Decoder_Setting": f"stay={stay:.2f}",
                    "Matched": abs(stay - TRUE_STAY_PROB) < 1e-9,
                    **_accuracy_columns(result),
                }
            )
    _write_csv(MISMATCH_CSV_PATH, rows)
    return rows


def dwell_sweep():
    rows = []
    for noise in ("medium", "high"):
        for k, stay in enumerate(DWELL_STAY_PROBS):
            sim = GarageSimulator(
                num_floors=EXTRA_FLOORS, A=banded_transition_matrix(EXTRA_FLOORS, stay)
            )
            result = run_condition(
                sim, sim.create_hmm_model(noise), noise,
                seed_cell=400 + 10 * NOISE_LEVELS.index(noise) + k,
            )
            cols = _accuracy_columns(result)
            rows.append(
                {
                    "Noise_Level": noise,
                    "Stay_Prob": stay,
                    "Expected_Dwell_Steps": round(1.0 / (1.0 - stay), 2),
                    **cols,
                    "Vit_minus_Naive_pp": round(100 * (cols["Viterbi_Acc"] - cols["Naive_Acc"]), 3),
                }
            )
    _write_csv(DWELL_CSV_PATH, rows)
    return rows


def dropout_by_floor_type():
    rows = []
    sim = GarageSimulator(num_floors=EXTRA_FLOORS)
    for noise in ("medium", "high"):
        hmm = sim.create_hmm_model(noise)
        for p_drop, duration in DROPOUT_CONDITIONS:
            # Same seed_cell for every dropout setting: the floor paths and sensor noise
            # differ only through the dropout mask's use of the RNG, not by design.
            result = run_condition(
                sim, hmm, noise, p_drop=p_drop, duration=duration,
                seed_cell=500 + NOISE_LEVELS.index(noise),
            )
            c = result["_counts"]
            row = {
                "Noise_Level": noise,
                "GPS_Dropout_Rate": p_drop,
                "GPS_Dropout_Duration": duration,
                "Effective_Dropout_Frac": round(c["dropout_frac"], 4),
                "Roof_Step_Share": round(c["roof_steps"] / (c["roof_steps"] + c["indoor_steps"]), 4),
            }
            for name in ("Viterbi", "Naive"):
                row[f"{name}_Roof_Acc"] = round(result[name]["roof_hit"] / c["roof_steps"], 4)
                row[f"{name}_Indoor_Acc"] = round(result[name]["indoor_hit"] / c["indoor_steps"], 4)
                row[f"{name}_Acc"] = round(sum(result[name]["acc"]) / len(result[name]["acc"]), 4)
            rows.append(row)
    _write_csv(DROPOUT_FLOOR_CSV_PATH, rows)
    return rows


def add_pressure_drift(observations, total_hpa, sign):
    """Adds a drift that grows linearly from 0 at t = 1 to sign * total_hpa at t = T."""
    T = len(observations)
    if T < 2 or total_hpa == 0.0:
        return list(observations)
    return [
        (P + sign * total_hpa * t / (T - 1), G, C, d)
        for t, (P, G, C, d) in enumerate(observations)
    ]


def pressure_drift():
    rows = []
    sim = GarageSimulator(num_floors=EXTRA_FLOORS)
    for noise in ("medium", "high"):
        hmm = sim.create_hmm_model(noise)
        for total in DRIFT_TOTALS_HPA:
            # Same trips for every drift level; the drift's sign alternates by trial.
            result = run_condition(
                sim, hmm, noise, seed_cell=600 + NOISE_LEVELS.index(noise),
                obs_transform=lambda obs, trial, total=total: add_pressure_drift(
                    obs, total, 1 if trial % 2 == 0 else -1
                ),
            )
            cols = _accuracy_columns(result)
            rows.append(
                {
                    "Noise_Level": noise,
                    "Drift_Total_hPa": total,
                    "Drift_Floors": round(total / 0.36, 2),
                    **cols,
                    "Vit_minus_Naive_pp": round(100 * (cols["Viterbi_Acc"] - cols["Naive_Acc"]), 3),
                }
            )
    _write_csv(DRIFT_CSV_PATH, rows)
    return rows


def run_extra_experiments():
    print("=" * 60)
    print(f"EXTRA EXPERIMENTS ({EXTRA_TRIALS} paired trials per condition, F={EXTRA_FLOORS}, "
          f"T={EXTRA_TRIP_LENGTH})")
    print("=" * 60)
    noise_ratio_sweep()
    model_mismatch()
    dwell_sweep()
    dropout_by_floor_type()
    pressure_drift()
    random.seed()  # leave the global RNG unseeded for anything that runs afterwards


if __name__ == "__main__":
    run_extra_experiments()

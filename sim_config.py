"""
Central simulation and experimental-sweep parameters.

Physical constants follow a standard barometric lapse approximation (~0.12 hPa/m;
we use 0.36 hPa per 3 m floor height). See docs/REFERENCES.md for literature context.
"""

from pathlib import Path

# --- Physical / sensor defaults (GarageSimulator) ---

SEA_LEVEL_PRESSURE_HPA = 1013.25
METERS_PER_FLOOR = 3.0
PRESSURE_DROP_PER_FLOOR_HPA = 0.36  # ~0.12 hPa/m × 3 m

PRESSURE_BOUNDS = (950.0, 1050.0)
GPS_BOUNDS = (0.0, 1.0)
TURNS_BOUNDS = (0.0, 10.0)

GPS_MEAN_ROOF = 0.85
GPS_MEAN_INDOOR = 0.10
TURNS_MEAN_ROOF = 0.30
TURNS_MEAN_INDOOR = 0.80

# Sensor noise: (sigma_pressure, sigma_gps, sigma_turns)
NOISE_SIGMAS = {
    "low": (0.05, 0.05, 0.08),
    "medium": (0.20, 0.15, 0.25),
    "high": (0.50, 0.30, 0.50),
}

NOISE_LEVELS = ("low", "medium", "high")

# --- Experimental sweep grid ---

SWEEP_FLOOR_COUNTS = [3, 5, 8]
SWEEP_TRIP_LENGTHS = [20, 50, 100]
SWEEP_DROPOUT_RATES = [0.0, 0.3, 0.6]
# D=1: i.i.d. Bernoulli dropout per timestep (legacy behavior).
# D>1: contiguous GPS outage bursts of fixed length D timesteps.
# With p_drop = 0 the duration has no effect, so only D=1 is run there (see sweep_cells()).
SWEEP_DROPOUT_DURATIONS = [1, 3, 5]
SWEEP_NOISE_LEVELS = list(NOISE_LEVELS)

DEFAULT_TRIALS_PER_CELL = 30
RECOMMENDED_TRIALS_FOR_REPORT = 100
DEFAULT_RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CSV_PATH = RESULTS_DIR / "simulation_results.csv"
RUNTIME_CSV_PATH = RESULTS_DIR / "runtime_benchmark.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_MD_PATH = PROJECT_ROOT / "docs" / "RESULTS.md"
NOISE_RATIO_CSV_PATH = RESULTS_DIR / "noise_ratio_sweep.csv"
MISMATCH_CSV_PATH = RESULTS_DIR / "model_mismatch.csv"
DWELL_CSV_PATH = RESULTS_DIR / "dwell_sweep.csv"
DROPOUT_FLOOR_CSV_PATH = RESULTS_DIR / "dropout_by_floor_type.csv"
DRIFT_CSV_PATH = RESULTS_DIR / "pressure_drift.csv"

CSV_FIELDS = [
    "Floor_Count",
    "Trip_Length",
    "GPS_Dropout_Rate",
    "GPS_Dropout_Duration",
    "Noise_Level",
    "Vit_Timestep_Acc",
    "Vit_Seq_Match",
    "Vit_Phys_Valid",
    "Naive_Timestep_Acc",
    "Naive_Seq_Match",
    "Naive_Phys_Valid",
    "Accuracy_Diff_Pct",
    "Vit_Timestep_Std",
    "Naive_Timestep_Std",
    "Trials",
    "Greedy_Timestep_Acc",
    "Greedy_Timestep_Std",
    "Post_Timestep_Acc",
    "Post_Timestep_Std",
    "Post_Phys_Valid",
    "Naive_Illegal_Jumps_Per_100",
    "Post_Illegal_Jumps_Per_100",
    "Effective_Dropout_Frac",
]


def get_noise_sigmas(noise_level):
    """Named tier ("low"/"medium"/"high") or an explicit (sigma_P, sigma_G, sigma_C) tuple."""
    if isinstance(noise_level, (tuple, list)):
        return tuple(noise_level)
    try:
        return NOISE_SIGMAS[noise_level]
    except KeyError as e:
        raise ValueError(f"Unknown noise level: {noise_level}") from e


def noise_sigmas_for_ratio(ratio):
    """
    Sigmas whose pressure noise is `ratio` x the floor spacing (sigma_P / 0.36 hPa).
    GPS and turn noise are scaled by the same factor relative to the "medium" tier,
    so one number controls how ambiguous every channel is.
    """
    base_p, base_g, base_c = NOISE_SIGMAS["medium"]
    sigma_p = ratio * PRESSURE_DROP_PER_FLOOR_HPA
    k = sigma_p / base_p
    return (sigma_p, base_g * k, base_c * k)


def sweep_cells():
    """All (F, T, p_drop, D, noise) cells; D is only varied when p_drop > 0."""
    cells = []
    for F in SWEEP_FLOOR_COUNTS:
        for T in SWEEP_TRIP_LENGTHS:
            for p_drop in SWEEP_DROPOUT_RATES:
                durations = SWEEP_DROPOUT_DURATIONS if p_drop > 0 else SWEEP_DROPOUT_DURATIONS[:1]
                for D in durations:
                    for noise in SWEEP_NOISE_LEVELS:
                        cells.append((F, T, p_drop, D, noise))
    return cells


def sweep_grid_size() -> int:
    return len(sweep_cells())

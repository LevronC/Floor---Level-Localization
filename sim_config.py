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
SWEEP_DROPOUT_DURATIONS = [1, 3, 5]
SWEEP_NOISE_LEVELS = list(NOISE_LEVELS)

DEFAULT_TRIALS_PER_CELL = 30
RECOMMENDED_TRIALS_FOR_REPORT = 100
DEFAULT_RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "simulation_results.csv"
RUNTIME_CSV_PATH = PROJECT_ROOT / "runtime_benchmark.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_MD_PATH = PROJECT_ROOT / "docs" / "RESULTS.md"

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
]


def get_noise_sigmas(noise_level: str):
    try:
        return NOISE_SIGMAS[noise_level]
    except KeyError as e:
        raise ValueError(f"Unknown noise level: {noise_level}") from e


def sweep_grid_size() -> int:
    return (
        len(SWEEP_FLOOR_COUNTS)
        * len(SWEEP_TRIP_LENGTHS)
        * len(SWEEP_DROPOUT_RATES)
        * len(SWEEP_DROPOUT_DURATIONS)
        * len(SWEEP_NOISE_LEVELS)
    )

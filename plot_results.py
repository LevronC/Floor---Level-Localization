"""Generate figures from simulation_results.csv (requires matplotlib)."""

import csv
from collections import defaultdict
from pathlib import Path

from sim_config import DEFAULT_CSV_PATH, FIGURES_DIR, SWEEP_NOISE_LEVELS


def _load_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(rows, key):
    vals = [float(r[key]) for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def _aggregate_by(rows, field, metric):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[field]].append(float(row[metric]))
    labels = sorted(buckets.keys(), key=lambda x: (isinstance(x, str), x))
    means = [sum(buckets[k]) / len(buckets[k]) for k in labels]
    return labels, means


def generate_plots(csv_path=None, figures_dir=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit(
            "matplotlib is required for plots. Install with: pip install matplotlib"
        ) from e

    csv_path = Path(csv_path or DEFAULT_CSV_PATH)
    figures_dir = Path(figures_dir or FIGURES_DIR)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(csv_path)
    if not rows:
        raise SystemExit(f"No data in {csv_path}")

    # 1. Timestep accuracy by noise
    labels, vit = _aggregate_by(rows, "Noise_Level", "Vit_Timestep_Acc")
    _, naive = _aggregate_by(rows, "Noise_Level", "Naive_Timestep_Acc")
    order = [n for n in SWEEP_NOISE_LEVELS if n in labels]
    vit = [_mean([r for r in rows if r["Noise_Level"] == n], "Vit_Timestep_Acc") for n in order]
    naive = [_mean([r for r in rows if r["Noise_Level"] == n], "Naive_Timestep_Acc") for n in order]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(order))
    ax.plot(x, vit, marker="o", label="Viterbi")
    ax.plot(x, naive, marker="s", label="Naive snap")
    ax.set_xticks(list(x), [s.upper() for s in order])
    ax.set_ylabel("Timestep accuracy")
    ax.set_title("Accuracy vs sensor noise (sweep average)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "accuracy_vs_noise.png", dpi=150)
    plt.close(fig)

    # 2. Physical validity by noise
    fig, ax = plt.subplots(figsize=(7, 4))
    vit_v = [_mean([r for r in rows if r["Noise_Level"] == n], "Vit_Phys_Valid") for n in order]
    naive_v = [_mean([r for r in rows if r["Noise_Level"] == n], "Naive_Phys_Valid") for n in order]
    ax.plot(x, vit_v, marker="o", label="Viterbi")
    ax.plot(x, naive_v, marker="s", label="Naive snap")
    ax.set_xticks(list(x), [s.upper() for s in order])
    ax.set_ylabel("Physical validity rate")
    ax.set_title("Physically valid paths vs noise")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "validity_vs_noise.png", dpi=150)
    plt.close(fig)

    # 3. Accuracy gap vs trip length (medium noise, avg over other factors)
    trip_labels, _ = _aggregate_by(rows, "Trip_Length", "Accuracy_Diff_Pct")
    trip_labels = sorted(int(t) for t in trip_labels)
    diffs = []
    for T in trip_labels:
        subset = [r for r in rows if int(r["Trip_Length"]) == T and r["Noise_Level"] == "medium"]
        diffs.append(_mean(subset, "Accuracy_Diff_Pct") if subset else 0.0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(t) for t in trip_labels], diffs, color="steelblue")
    ax.set_xlabel("Trip length T")
    ax.set_ylabel("Viterbi − Naive accuracy (pp)")
    ax.set_title("Accuracy gain vs trip length (medium noise)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "accuracy_gain_vs_trip_length.png", dpi=150)
    plt.close(fig)

    print(f">>> Figures written to {figures_dir}/")
    return figures_dir

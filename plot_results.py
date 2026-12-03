"""Generate figures from the sweep, runtime, and extra-experiment CSVs (requires matplotlib)."""

import csv
import math
from pathlib import Path

from sim_config import (
    DEFAULT_CSV_PATH,
    DROPOUT_FLOOR_CSV_PATH,
    DRIFT_CSV_PATH,
    DWELL_CSV_PATH,
    FIGURES_DIR,
    MISMATCH_CSV_PATH,
    NOISE_RATIO_CSV_PATH,
    RUNTIME_CSV_PATH,
    SWEEP_NOISE_LEVELS,
)

# Fixed decoder -> color/marker mapping, identical in every figure (colorblind-validated
# categorical palette; markers + legends carry identity so color is never the only cue).
STYLE = {
    "Viterbi": {"color": "#2a78d6", "marker": "o"},
    "Naive": {"color": "#eb6834", "marker": "s"},
    "Greedy": {"color": "#1baf7a", "marker": "^"},
    "Posterior": {"color": "#eda100", "marker": "D"},
    "Viterbi (dense)": {"color": "#e87ba4", "marker": "v"},
}
# Column prefix in simulation_results.csv for each decoder
SWEEP_PREFIX = {"Viterbi": "Vit", "Naive": "Naive", "Greedy": "Greedy", "Posterior": "Post"}
CI_NOTE = "error bars: 95% CI over Monte Carlo trials"


def _load_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(rows, key):
    vals = [float(r[key]) for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def _group_mean_ci(rows, prefix):
    """
    Mean timestep accuracy over a group of sweep cells and its 95% CI.
    Cells are independent, so Var(mean of k cell means) = sum_i s_i^2 / n_i / k^2.
    """
    k = len(rows)
    mean = _mean(rows, f"{prefix}_Timestep_Acc")
    var = sum(float(r[f"{prefix}_Timestep_Std"]) ** 2 / float(r["Trials"]) for r in rows) / k**2
    return mean, 1.96 * math.sqrt(var)


def _style_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, figures_dir, name):
    fig.tight_layout()
    fig.savefig(figures_dir / name, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)


def _plot_sweep(plt, rows, figures_dir):
    order = [n for n in SWEEP_NOISE_LEVELS if any(r["Noise_Level"] == n for r in rows)]
    x = list(range(len(order)))

    # 1. Timestep accuracy by noise tier, all decoders
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, prefix in SWEEP_PREFIX.items():
        stats = [_group_mean_ci([r for r in rows if r["Noise_Level"] == n], prefix) for n in order]
        ax.errorbar(
            x, [m for m, _ in stats], yerr=[c for _, c in stats], label=name, linewidth=2,
            markersize=7, capsize=3, **STYLE[name],
        )
    ax.set_xticks(x, [s.upper() for s in order])
    _style_axes(ax, "Noise tier", "Timestep accuracy", f"Accuracy vs noise (sweep average; {CI_NOTE})")
    ax.title.set_fontsize(10)
    ax.legend()
    _save(fig, figures_dir, "accuracy_vs_noise.png")

    # 2. Illegal jumps by noise tier (Viterbi and greedy are 0 by construction)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, col in (("Naive", "Naive_Illegal_Jumps_Per_100"), ("Posterior", "Post_Illegal_Jumps_Per_100")):
        vals = [_mean([r for r in rows if r["Noise_Level"] == n], col) for n in order]
        ax.plot(x, vals, label=name, linewidth=2, markersize=7, **STYLE[name])
    ax.set_xticks(x, [s.upper() for s in order])
    _style_axes(
        ax, "Noise tier", "Illegal jumps (|Δfloor| > 1) per 100 steps",
        "Physically impossible transitions in decoded paths",
    )
    ax.legend(title="Viterbi & greedy: 0 by construction")
    _save(fig, figures_dir, "validity_vs_noise.png")

    # 3. Accuracy gain vs trip length (medium noise)
    trips = sorted({int(r["Trip_Length"]) for r in rows})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    gains, errs = [], []
    for T in trips:
        subset = [r for r in rows if int(r["Trip_Length"]) == T and r["Noise_Level"] == "medium"]
        mv, cv = _group_mean_ci(subset, "Vit")
        mn, cn = _group_mean_ci(subset, "Naive")
        gains.append(100 * (mv - mn))
        errs.append(100 * math.sqrt(cv**2 + cn**2))  # conservative (ignores pairing)
    ax.bar([str(t) for t in trips], gains, yerr=errs, capsize=4, color=STYLE["Viterbi"]["color"], width=0.55)
    _style_axes(ax, "Trip length T", "Viterbi − Naive accuracy (pp)", "Accuracy gain vs trip length (medium noise)")
    _save(fig, figures_dir, "accuracy_gain_vs_trip_length.png")


def _plot_runtime(plt, rows, figures_dir):
    T_fixed = max(int(r["Trip_Length"]) for r in rows)
    for mode, fname, subtitle in (
        ("precomputed", "runtime_dp_only.png", "decoder work only (emissions precomputed)"),
        ("full", "runtime_end_to_end.png", "including emission evaluation"),
    ):
        subset = sorted(
            (r for r in rows if r["Emission_Mode"] == mode and int(r["Trip_Length"]) == T_fixed),
            key=lambda r: int(r["Floor_Count"]),
        )
        F = [int(r["Floor_Count"]) for r in subset]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for name, col in (
            ("Naive", "Naive_ms"),
            ("Greedy", "Greedy_ms"),
            ("Viterbi", "Viterbi_ms"),
            ("Posterior", "Posterior_ms"),
            ("Viterbi (dense)", "Viterbi_Dense_ms"),
        ):
            ax.plot(F, [float(r[col]) for r in subset], label=name, linewidth=2, markersize=7, **STYLE[name])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(F, [str(f) for f in F])
        _style_axes(ax, "Floors F (log scale)", "ms per trip (log scale)", f"Decode time vs F at T={T_fixed}: {subtitle}")
        ax.title.set_fontsize(10)
        ax.legend()
        _save(fig, figures_dir, fname)


def _plot_noise_ratio(plt, rows, figures_dir):
    x = [float(r["Noise_Ratio"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in ("Viterbi", "Posterior", "Greedy", "Naive"):
        ax.errorbar(
            x, [float(r[f"{name}_Acc"]) for r in rows], yerr=[float(r[f"{name}_CI95"]) for r in rows],
            label=name, linewidth=2, markersize=6, capsize=3, **STYLE[name],
        )
    ax.axvline(1.0, color="#888888", linewidth=1, linestyle="--")
    ax.annotate("σ_P = one floor of pressure", (1.0, 0.98), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color="#555555", va="top")
    _style_axes(ax, "Noise ratio σ_P / (0.36 hPa per floor)", "Timestep accuracy",
                f"Accuracy vs sensor noise (F=5, T=100; {CI_NOTE})")
    ax.title.set_fontsize(10)
    ax.legend()
    _save(fig, figures_dir, "noise_ratio_accuracy.png")


def _plot_mismatch(plt, rows, figures_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, noise in zip(axes, ("medium", "high")):
        subset = [r for r in rows if r["Mismatch"] == f"transition ({noise} noise)"]
        x = [float(r["Decoder_Setting"].split("=")[1]) for r in subset]
        for name in ("Viterbi", "Posterior", "Greedy", "Naive"):
            ax.errorbar(
                x, [float(r[f"{name}_Acc"]) for r in subset], yerr=[float(r[f"{name}_CI95"]) for r in subset],
                label=name, linewidth=2, markersize=6, capsize=3, **STYLE[name],
            )
        ax.axvline(0.7, color="#888888", linewidth=1, linestyle="--")
        _style_axes(ax, "Decoder's assumed P(stay)  (true = 0.7, dashed)", "Timestep accuracy", f"{noise.capitalize()} noise")
    axes[0].legend()
    fig.suptitle("Transition-model mismatch (95% CI)", fontsize=11)
    _save(fig, figures_dir, "model_mismatch_transition.png")


def _plot_dwell(plt, rows, figures_dir):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for noise, ls in (("medium", "-"), ("high", "--")):
        subset = [r for r in rows if r["Noise_Level"] == noise]
        x = [float(r["Expected_Dwell_Steps"]) for r in subset]
        gain = [float(r["Vit_minus_Naive_pp"]) for r in subset]
        err = [100 * math.sqrt(float(r["Viterbi_CI95"]) ** 2 + float(r["Naive_CI95"]) ** 2) for r in subset]
        ax.errorbar(x, gain, yerr=err, linestyle=ls, linewidth=2, markersize=6, capsize=3,
                    label=f"{noise} noise", color=STYLE["Viterbi"]["color"],
                    marker="o" if noise == "medium" else "s")
    ax.set_xscale("log")
    ax.set_xticks([2, 3.33, 6.67, 20, 100], ["2", "3.3", "6.7", "20", "100"])
    _style_axes(ax, "Expected steps spent on a floor, 1/(1−P(stay))  (log scale)",
                "Viterbi − Naive accuracy (pp)", "Benefit of sequence decoding vs floor dwell time")
    ax.legend()
    _save(fig, figures_dir, "dwell_gain.png")


def _plot_dropout(plt, rows, figures_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, noise in zip(axes, ("medium", "high")):
        subset = sorted((r for r in rows if r["Noise_Level"] == noise), key=lambda r: float(r["Effective_Dropout_Frac"]))
        x = [float(r["Effective_Dropout_Frac"]) for r in subset]
        for name in ("Viterbi", "Naive"):
            ax.plot(x, [float(r[f"{name}_Roof_Acc"]) for r in subset], label=f"{name}, roof steps",
                    linewidth=2, markersize=6, **STYLE[name])
            ax.plot(x, [float(r[f"{name}_Indoor_Acc"]) for r in subset], label=f"{name}, indoor steps",
                    linewidth=2, markersize=6, linestyle="--", color=STYLE[name]["color"],
                    marker=STYLE[name]["marker"], markerfacecolor="white")
        _style_axes(ax, "Fraction of timesteps without GPS", "Timestep accuracy", f"{noise.capitalize()} noise")
    axes[0].legend(fontsize=8)
    fig.suptitle("GPS dropout mostly costs roof accuracy (GPS only separates roof from indoor)", fontsize=11)
    _save(fig, figures_dir, "dropout_roof_vs_indoor.png")


def _plot_drift(plt, rows, figures_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, noise in zip(axes, ("medium", "high")):
        subset = [r for r in rows if r["Noise_Level"] == noise]
        x = [float(r["Drift_Floors"]) for r in subset]
        for name in ("Viterbi", "Posterior", "Greedy", "Naive"):
            ax.errorbar(x, [float(r[f"{name}_Acc"]) for r in subset],
                        yerr=[float(r[f"{name}_CI95"]) for r in subset],
                        label=name, linewidth=2, markersize=6, capsize=3, **STYLE[name])
        _style_axes(ax, "Pressure drift by the end of the trip (floors of pressure, 0.36 hPa each)",
                    "Timestep accuracy", f"{noise.capitalize()} noise")
    axes[0].legend(fontsize=8)
    fig.suptitle("Uncorrected barometric drift: every decoder loses accuracy as the reference drifts", fontsize=11)
    _save(fig, figures_dir, "pressure_drift.png")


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
    _plot_sweep(plt, rows, figures_dir)

    optional = (
        (RUNTIME_CSV_PATH, _plot_runtime),
        (NOISE_RATIO_CSV_PATH, _plot_noise_ratio),
        (MISMATCH_CSV_PATH, _plot_mismatch),
        (DWELL_CSV_PATH, _plot_dwell),
        (DROPOUT_FLOOR_CSV_PATH, _plot_dropout),
        (DRIFT_CSV_PATH, _plot_drift),
    )
    for path, plot_fn in optional:
        if Path(path).is_file():
            plot_fn(plt, _load_rows(path), figures_dir)
        else:
            print(f"Skipping figure: {Path(path).name} not found")

    print(f">>> Figures written to {figures_dir}/")
    return figures_dir

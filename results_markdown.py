"""Build docs/RESULTS.md from simulation and runtime CSVs."""

import csv
from datetime import datetime, timezone
from pathlib import Path

from sim_config import (
    DEFAULT_CSV_PATH,
    RESULTS_MD_PATH,
    RUNTIME_CSV_PATH,
    SWEEP_DROPOUT_DURATIONS,
    SWEEP_NOISE_LEVELS,
)


def _load_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(rows, key):
    if not rows:
        return 0.0
    return sum(float(r[key]) for r in rows) / len(rows)


def _best_worst_gap(rows):
    if not rows:
        return None, 0.0
    best = max(rows, key=lambda r: float(r["Accuracy_Diff_Pct"]))
    return best, float(best["Accuracy_Diff_Pct"])


def write_results_md(
    sweep_csv=None,
    runtime_csv=None,
    output_path=None,
):
    sweep_csv = Path(sweep_csv or DEFAULT_CSV_PATH)
    runtime_csv = Path(runtime_csv or RUNTIME_CSV_PATH)
    output_path = Path(output_path or RESULTS_MD_PATH)

    rows = _load_csv(sweep_csv)
    runtime = _load_csv(runtime_csv)
    if not rows:
        raise SystemExit(f"Missing sweep data: {sweep_csv}")

    best_row, best_gap = _best_worst_gap(rows)
    vit_valid = _mean(rows, "Vit_Phys_Valid")
    naive_valid = _mean(rows, "Naive_Phys_Valid")

    lines = [
        "# Experimental Results (auto-generated)",
        "",
        f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_",
        "",
        "Scope: **simulated** garage trips only. See [SIMULATION.md](SIMULATION.md) for assumptions.",
        "",
        "## 1. When does Viterbi beat naive snap?",
        "",
        "**Information:** Viterbi uses transition constraints and the full observation sequence; "
        "naive snap uses only the current timestep emission. The largest average timestep-accuracy "
        f"gaps appear under **high noise** and longer trips where local mistakes compound.",
        "",
        "| Noise (avg over sweep) | Viterbi acc | Naive acc | Gap (pp) |",
        "|------------------------|-------------|-----------|----------|",
    ]

    for noise in SWEEP_NOISE_LEVELS:
        subset = [r for r in rows if r["Noise_Level"] == noise]
        v = _mean(subset, "Vit_Timestep_Acc") * 100
        n = _mean(subset, "Naive_Timestep_Acc") * 100
        lines.append(f"| {noise} | {v:.1f}% | {n:.1f}% | {v - n:+.1f} |")

    lines.extend(
        [
            "",
            f"**Largest single-cell gap:** {best_gap:+.2f} pp "
            f"(F={best_row['Floor_Count']}, T={best_row['Trip_Length']}, "
            f"p_drop={best_row['GPS_Dropout_Rate']}, D={best_row['GPS_Dropout_Duration']}, "
            f"noise={best_row['Noise_Level']}).",
            "",
            "## 2. Physical validity",
            "",
            f"- Viterbi physical validity (mean over sweep): **{vit_valid:.1%}**",
            f"- Naive physical validity (mean over sweep): **{naive_valid:.1%}**",
            "",
            "Naive snap often produces illegal floor jumps when emissions are ambiguous; "
            "Viterbi stays on banded transitions by construction.",
            "",
            "## 3. GPS dropout duration",
            "",
            "| Duration D | Viterbi acc | Naive acc |",
            "|------------|-------------|-----------|",
        ]
    )

    for d in SWEEP_DROPOUT_DURATIONS:
        subset = [r for r in rows if int(r["GPS_Dropout_Duration"]) == d]
        v = _mean(subset, "Vit_Timestep_Acc") * 100
        n = _mean(subset, "Naive_Timestep_Acc") * 100
        label = "i.i.d." if d == 1 else f"{d}-step burst"
        lines.append(f"| {label} | {v:.1f}% | {n:.1f}% |")

    lines.extend(["", "## 4. Computational cost", ""])

    if runtime:
        max_ratio_row = max(runtime, key=lambda r: float(r["Viterbi_over_Naive"]))
        lines.append(
            "Wall-clock decode time per trip (see `runtime_benchmark.csv`). "
            f"Viterbi is ~**{float(max_ratio_row['Viterbi_over_Naive']):.2f}×** "
            f"slower than naive at most in the benchmark grid "
            f"(F={max_ratio_row['Floor_Count']}, T={max_ratio_row['Trip_Length']}). "
            "Both scale roughly linearly in trip length and floor count for this implementation."
        )
    else:
        lines.append("_Run `python run_analysis.py` to generate runtime_benchmark.csv._")

    lines.extend(
        [
            "",
            "## 5. Limitations",
            "",
            "- Simulated sensors and **known** HMM parameters (no model mismatch experiment yet).",
            "- GPS dropout uses Bernoulli (D=1) or fixed bursts with cooldown (D>1).",
            "- Flat GPS likelihood during dropout; no map, BLE, or IMU fusion.",
            "- Conclusions describe **algorithm behavior under stated assumptions**, not deployed garage accuracy.",
            "",
            "## 6. Figures",
            "",
            "After `python run_analysis.py`: `figures/accuracy_vs_noise.png`, "
            "`validity_vs_noise.png`, `accuracy_gain_vs_trip_length.png`.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f">>> Results summary written to {output_path}")
    return output_path

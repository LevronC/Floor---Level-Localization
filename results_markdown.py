"""Build docs/RESULTS.md from the sweep, runtime, and extra-experiment CSVs."""

import csv
import math
from datetime import datetime, timezone
from pathlib import Path

from sim_config import (
    DEFAULT_CSV_PATH,
    DROPOUT_FLOOR_CSV_PATH,
    DRIFT_CSV_PATH,
    DWELL_CSV_PATH,
    MISMATCH_CSV_PATH,
    NOISE_RATIO_CSV_PATH,
    RESULTS_MD_PATH,
    RUNTIME_CSV_PATH,
    SWEEP_DROPOUT_DURATIONS,
    SWEEP_NOISE_LEVELS,
)

DECODER_PREFIX = (("Viterbi", "Vit"), ("Posterior", "Post"), ("Greedy", "Greedy"), ("Naive", "Naive"))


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


def _group_ci(rows, prefix):
    """95% CI half-width of the mean of independent cell means (see plot_results._group_mean_ci)."""
    k = len(rows)
    var = sum(float(r[f"{prefix}_Timestep_Std"]) ** 2 / float(r["Trials"]) for r in rows) / k**2
    return 1.96 * math.sqrt(var)


def _pct(x):
    return f"{100 * float(x):.1f}%"


def _sweep_sections(rows):
    trials = rows[0].get("Trials", "?")
    best = max(rows, key=lambda r: float(r["Accuracy_Diff_Pct"]))
    lines = [
        "## 1. Main sweep: when does sequence decoding beat naive snap?",
        "",
        f"{len(rows)} grid cells x {trials} seeded trials each (`simulation_results.csv`). "
        "Values are means over cells; ± is a 95% confidence interval over Monte Carlo trials.",
        "",
        "| Noise tier | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |",
        "|------------|---------|-----------|--------|-------|-----------------|",
    ]
    for noise in SWEEP_NOISE_LEVELS:
        subset = [r for r in rows if r["Noise_Level"] == noise]
        cells = []
        for _, prefix in DECODER_PREFIX:
            cells.append(f"{100 * _mean(subset, f'{prefix}_Timestep_Acc'):.1f}% ± {100 * _group_ci(subset, prefix):.1f}")
        gap = 100 * (_mean(subset, "Vit_Timestep_Acc") - _mean(subset, "Naive_Timestep_Acc"))
        lines.append(f"| {noise} | {' | '.join(cells)} | {gap:+.1f} pp |")
    lines += [
        "",
        f"**Largest single-cell gap:** {float(best['Accuracy_Diff_Pct']):+.1f} pp "
        f"(F={best['Floor_Count']}, T={best['Trip_Length']}, p_drop={best['GPS_Dropout_Rate']}, "
        f"D={best['GPS_Dropout_Duration']}, noise={best['Noise_Level']}).",
        "",
        "- The **low** tier is too easy to separate the decoders (every method is ~100%). "
        "Section 5 replaces the three tiers with a continuous noise sweep.",
        "- **Posterior (forward-backward) decoding** scores slightly higher than Viterbi on *timestep* "
        "accuracy. That is expected: it maximizes the expected number of correct timesteps, while "
        "Viterbi maximizes the probability of the whole path.",
        "- **Greedy** uses the same transition model as Viterbi but commits immediately. It sits "
        "between naive and Viterbi at medium noise and falls to naive-level at high noise, showing "
        "that the benefit comes from *global* optimization, not merely from knowing A.",
        "",
        "## 2. Physical validity",
        "",
        "Viterbi and greedy can only follow transitions with A > 0, so with a banded A their paths are "
        "valid **by construction** (a structural guarantee, not an experimental finding). "
        "The measurable question is how often the other decoders break the constraint:",
        "",
        "| Noise tier | Naive: paths fully valid | Naive: illegal jumps / 100 steps | "
        "Posterior: paths fully valid | Posterior: illegal jumps / 100 steps |",
        "|---|---|---|---|---|",
    ]
    for noise in SWEEP_NOISE_LEVELS:
        subset = [r for r in rows if r["Noise_Level"] == noise]
        lines.append(
            f"| {noise} | {_pct(_mean(subset, 'Naive_Phys_Valid'))} | "
            f"{_mean(subset, 'Naive_Illegal_Jumps_Per_100'):.3f} | "
            f"{_pct(_mean(subset, 'Post_Phys_Valid'))} | {_mean(subset, 'Post_Illegal_Jumps_Per_100'):.3f} |"
        )
    lines += [
        "",
        "## 3. GPS dropout duration (main sweep, cells with p_drop > 0)",
        "",
        "For D > 1, `p_drop` is a burst-*start* probability, so longer bursts also mean more time "
        "without GPS. The effective dropout fraction is reported so the two effects are not confused.",
        "",
        "| Duration D | Effective dropout fraction | Viterbi acc | Naive acc |",
        "|------------|----------------------------|-------------|-----------|",
    ]
    dropout_rows = [r for r in rows if float(r["GPS_Dropout_Rate"]) > 0]
    for d in SWEEP_DROPOUT_DURATIONS:
        subset = [r for r in dropout_rows if int(r["GPS_Dropout_Duration"]) == d]
        label = "1 (i.i.d.)" if d == 1 else f"{d} (bursts)"
        lines.append(
            f"| {label} | {_pct(_mean(subset, 'Effective_Dropout_Frac'))} | "
            f"{_pct(_mean(subset, 'Vit_Timestep_Acc'))} | {_pct(_mean(subset, 'Naive_Timestep_Acc'))} |"
        )
    return lines


def _dropout_floor_section(rows):
    if not rows:
        return []
    lines = [
        "",
        "### Why dropout barely moves the averages (`dropout_by_floor_type.csv`)",
        "",
        "In the simulator GPS strength (and turn count) only distinguishes the **roof** from indoor "
        "floors; only pressure separates indoor floors from each other. So dropout should mainly cost "
        "roof accuracy. F=5, T=100, 200 paired trials per row:",
        "",
        "| Noise | p_drop | D | Time without GPS | Viterbi roof | Viterbi indoor | Naive roof | Naive indoor |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Noise_Level']} | {r['GPS_Dropout_Rate']} | {r['GPS_Dropout_Duration']} | "
            f"{_pct(r['Effective_Dropout_Frac'])} | {_pct(r['Viterbi_Roof_Acc'])} | "
            f"{_pct(r['Viterbi_Indoor_Acc'])} | {_pct(r['Naive_Roof_Acc'])} | {_pct(r['Naive_Indoor_Acc'])} |"
        )
    lines += [
        "",
        "Rows with the same time without GPS (p=0.3, D=5 vs p=0.6, D=1: both ~60%) give nearly the same "
        "accuracy, so under this model **what matters is how much of the trip lacks GPS, not how the "
        "outages are grouped**. That follows from the decoder treating dropout as a flat (uninformative) "
        "GPS likelihood at each step independently.",
    ]
    return lines


def _runtime_section(rows):
    lines = ["", "## 4. Computational cost (`runtime_benchmark.csv`)", ""]
    if not rows:
        return lines + ["_Run `python run_analysis.py` to generate runtime_benchmark.csv._"]
    T_max = max(int(r["Trip_Length"]) for r in rows)
    lines += [
        f"Per-trip time at T={T_max} (best of {3} timed batches). **Operation counts** are exact and are "
        "what the asymptotic claims rest on; timings are supporting evidence only.",
        "",
        "| F | Emission evals (all decoders) | Viterbi transition checks (banded) | (dense) | "
        "Decoder-only: naive ms | Viterbi ms | dense ms | dense / banded | End-to-end: naive ms | Viterbi ms | Viterbi / naive |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_key = {(int(r["Floor_Count"]), int(r["Trip_Length"]), r["Emission_Mode"]): r for r in rows}
    for F in sorted({int(r["Floor_Count"]) for r in rows}):
        pre = by_key.get((F, T_max, "precomputed"))
        full = by_key.get((F, T_max, "full"))
        if not pre or not full:
            continue
        lines.append(
            f"| {F} | {int(pre['Emission_Evals']):,} | {int(pre['Banded_Transition_Checks']):,} | "
            f"{int(pre['Dense_Transition_Checks']):,} | {float(pre['Naive_ms']):.2f} | "
            f"{float(pre['Viterbi_ms']):.2f} | {float(pre['Viterbi_Dense_ms']):.2f} | "
            f"{float(pre['Dense_over_Banded']):.1f}x | {float(full['Naive_ms']):.2f} | "
            f"{float(full['Viterbi_ms']):.2f} | {float(full['Viterbi_over_Naive']):.2f}x |"
        )
    lines += [
        "",
        "- Banded Viterbi does (T−1)(3F−2) transition checks, dense Viterbi (T−1)F². Their measured ratio "
        "grows roughly linearly in F, as predicted.",
        "- With emissions excluded, banded Viterbi is a roughly constant ~6–10x slower than naive "
        "(both O(TF); Viterbi's constant covers up to 3 predecessor checks, logs, and the trellis).",
        "- End to end, both decoders must evaluate all T·F emissions, which dominate the cost, so "
        "Viterbi is only ~1.3–1.4x slower than naive in practice.",
    ]
    return lines


def _extra_sections(noise_rows, mismatch_rows, dwell_rows):
    lines = []
    if noise_rows:
        lines += [
            "",
            "## 5. Continuous noise sweep (`noise_ratio_sweep.csv`)",
            "",
            "Noise ratio = σ_P / 0.36 hPa (pressure noise relative to one floor of pressure); GPS and turn "
            "noise scale by the same factor. F=5, T=100, p_drop=0.3, D=3, 200 paired trials (± = 95% CI).",
            "",
            "| Noise ratio | Viterbi | Posterior | Greedy | Naive | Naive illegal jumps / 100 |",
            "|---|---|---|---|---|---|",
        ]
        for r in noise_rows:
            cells = " | ".join(
                f"{100 * float(r[f'{n}_Acc']):.1f}% ± {100 * float(r[f'{n}_CI95']):.1f}"
                for n in ("Viterbi", "Posterior", "Greedy", "Naive")
            )
            lines.append(f"| {r['Noise_Ratio']} | {cells} | {float(r['Naive_Illegal_Jumps_Per_100']):.1f} |")
    if mismatch_rows:
        lines += [
            "",
            "## 6. Model mismatch (`model_mismatch.csv`)",
            "",
            "Every other experiment gives the decoder the simulator's exact parameters. Here the decoder "
            "is deliberately wrong. Same trips across rows of a block (paired), 200 trials, F=5, T=100.",
            "",
            "| Mismatch | True | Decoder assumes | Viterbi | Posterior | Greedy | Naive |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in mismatch_rows:
            mark = " ✓" if r["Matched"] == "True" else ""
            cells = " | ".join(_pct(r[f"{n}_Acc"]) for n in ("Viterbi", "Posterior", "Greedy", "Naive"))
            lines.append(f"| {r['Mismatch']} | {r['True_Setting']} | {r['Decoder_Setting']}{mark} | {cells} |")
        lines += [
            "",
            "✓ = decoder matches the simulator. Viterbi loses accuracy under every mismatch but stays above "
            "naive in every row with medium or high true noise. Greedy is fragile: an over-sticky A traps "
            "it on one floor because it can never revise an earlier choice. Assuming *more* noise than "
            "there is makes the decoder over-trust A: with true=low, assumed=high, Viterbi falls *below* "
            "naive, which never uses A. The sequence model only pays off when its assumptions are roughly right.",
        ]
    if dwell_rows:
        lines += [
            "",
            "## 7. How much is the transition model worth? (`dwell_sweep.csv`)",
            "",
            "True and decoder A share P(stay); expected time on a floor is 1/(1−P(stay)) steps.",
            "",
            "| Noise | P(stay) | Expected dwell (steps) | Viterbi | Naive | Viterbi − Naive |",
            "|---|---|---|---|---|---|",
        ]
        for r in dwell_rows:
            lines.append(
                f"| {r['Noise_Level']} | {r['Stay_Prob']} | {r['Expected_Dwell_Steps']} | "
                f"{_pct(r['Viterbi_Acc'])} | {_pct(r['Naive_Acc'])} | {float(r['Vit_minus_Naive_pp']):+.1f} pp |"
            )
        lines += [
            "",
            "Naive ignores A, so its accuracy barely changes; Viterbi's gain grows with dwell time because "
            "each floor visit gives it more consecutive observations to pool. The default simulator "
            "(P(stay) ≈ 0.7–0.8, a floor change every ~4 steps) is close to the *least* favorable end of "
            "this range for Viterbi.",
        ]
    return lines


def _drift_section(rows):
    if not rows:
        return []
    lines = [
        "",
        "## 8. Barometric drift (`pressure_drift.csv`)",
        "",
        "Pressure readings get a drift that grows linearly from 0 to the stated total by the end of the "
        "trip (sign alternating by trial); the decoder still assumes the fixed reference. F=5, T=100, "
        "p_drop=0.3, D=3, 200 paired trials, same trips at every drift level.",
        "",
        "| Noise | Drift at end (hPa) | (floors) | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = " | ".join(_pct(r[f"{n}_Acc"]) for n in ("Viterbi", "Posterior", "Greedy", "Naive"))
        lines.append(
            f"| {r['Noise_Level']} | {r['Drift_Total_hPa']} | {r['Drift_Floors']} | {cells} | "
            f"{float(r['Vit_minus_Naive_pp']):+.1f} pp |"
        )
    return lines


def write_results_md(sweep_csv=None, runtime_csv=None, output_path=None):
    sweep_csv = Path(sweep_csv or DEFAULT_CSV_PATH)
    runtime_csv = Path(runtime_csv or RUNTIME_CSV_PATH)
    output_path = Path(output_path or RESULTS_MD_PATH)

    rows = _load_csv(sweep_csv)
    if not rows:
        raise SystemExit(f"Missing sweep data: {sweep_csv}")

    lines = [
        "# Experimental Results (auto-generated)",
        "",
        f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `run_analysis.py`_",
        "",
        "Scope: **simulated** garage trips only. See [SIMULATION.md](SIMULATION.md) for assumptions. "
        "Decoders: Viterbi (MAP path), Posterior (forward-backward max-marginal), Greedy (online, "
        "transition-constrained, no lookahead), Naive (per-step argmax emission).",
        "",
    ]
    lines += _sweep_sections(rows)
    lines += _dropout_floor_section(_load_csv(DROPOUT_FLOOR_CSV_PATH))
    lines += _runtime_section(_load_csv(runtime_csv))
    lines += _extra_sections(
        _load_csv(NOISE_RATIO_CSV_PATH), _load_csv(MISMATCH_CSV_PATH), _load_csv(DWELL_CSV_PATH)
    )
    lines += _drift_section(_load_csv(DRIFT_CSV_PATH))
    lines += [
        "",
        "## 9. Limitations",
        "",
        "- Simulated sensors; conclusions describe **algorithm behavior under the stated assumptions**, "
        "not deployed garage accuracy.",
        "- Pressure is absolute with a known reference; real barometers drift with weather by several hPa "
        "per day. Section 8 measures the effect of uncorrected drift; no drift correction is implemented.",
        "- GPS dropout is independent of the floor (it is not more likely indoors), and is modeled as a "
        "flat GPS likelihood.",
        "- No map, BLE, or IMU fusion; one floor label per discrete timestep.",
        "",
        "## 10. Figures",
        "",
        "`figures/`: `accuracy_vs_noise.png`, `validity_vs_noise.png`, `accuracy_gain_vs_trip_length.png`, "
        "`runtime_dp_only.png`, `runtime_end_to_end.png`, `noise_ratio_accuracy.png`, "
        "`model_mismatch_transition.png`, `dwell_gain.png`, `dropout_roof_vs_indoor.png`, `pressure_drift.png`.",
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f">>> Results summary written to {output_path}")
    return output_path

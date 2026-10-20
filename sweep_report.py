"""Console summary tables for experimental sweep results."""

from sim_config import (
    SWEEP_DROPOUT_DURATIONS,
    SWEEP_DROPOUT_RATES,
    SWEEP_FLOOR_COUNTS,
    SWEEP_NOISE_LEVELS,
)


def _mean_metric(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def _print_comparison_table(title, rows, row_label, label_width, filter_key, filter_values):
    print(f"\n{title}")
    print("-" * 105)
    print(
        f"{row_label:<{label_width}} | {'Viterbi Accuracy':<18} | {'Viterbi Sequence Match':<24} | "
        f"{'Naive Accuracy':<16} | {'Naive Sequence Match'}"
    )
    print("-" * 105)
    for value in filter_values:
        matching = [r for r in rows if r[filter_key] == value]
        v_acc = _mean_metric(matching, "Vit_Timestep_Acc")
        v_match = _mean_metric(matching, "Vit_Seq_Match")
        n_acc = _mean_metric(matching, "Naive_Timestep_Acc")
        n_match = _mean_metric(matching, "Naive_Seq_Match")
        label = f"{value:.1f}" if isinstance(value, float) else str(value)
        print(
            f"{label:<{label_width}} | {v_acc:<18.2%} | {v_match:<24.2%} | "
            f"{n_acc:<16.2%} | {n_match:<20.2%}"
        )


def print_sweep_summary(results):
    """Print executive summary comparing Viterbi and Naive Snap across key conditions."""
    print("=" * 80)
    print("EXPERIMENTAL SWEEP RESULTS SUMMARY")
    print("=" * 80)

    print("\n1. IMPACT OF SENSOR NOISE LEVEL (Averaged across all other factors)")
    print("-" * 105)
    print(
        f"{'Noise Level':<12} | {'Viterbi Accuracy':<18} | {'Viterbi Validity':<18} | "
        f"{'Naive Accuracy':<16} | {'Naive Validity':<16} | {'Acc Boost'}"
    )
    print("-" * 105)
    for noise in SWEEP_NOISE_LEVELS:
        matching_rows = [r for r in results if r["Noise_Level"] == noise]
        v_acc = _mean_metric(matching_rows, "Vit_Timestep_Acc")
        v_val = _mean_metric(matching_rows, "Vit_Phys_Valid")
        n_acc = _mean_metric(matching_rows, "Naive_Timestep_Acc")
        n_val = _mean_metric(matching_rows, "Naive_Phys_Valid")
        print(
            f"{noise.upper():<12} | {v_acc:<18.2%} | {v_val:<18.2%} | "
            f"{n_acc:<16.2%} | {n_val:<16.2%} | +{v_acc - n_acc:+.1%}"
        )

    _print_comparison_table(
        "2. IMPACT OF GPS DROPOUT RATE (Averaged across duration, noise, floors, trip length)",
        results,
        "Dropout Rate",
        12,
        "GPS_Dropout_Rate",
        SWEEP_DROPOUT_RATES,
    )
    _print_comparison_table(
        "3. IMPACT OF GPS DROPOUT DURATION (burst length in timesteps; D=1 is i.i.d.)",
        results,
        "Duration D",
        12,
        "GPS_Dropout_Duration",
        SWEEP_DROPOUT_DURATIONS,
    )
    _print_comparison_table(
        "4. IMPACT OF GARAGE HEIGHT (FLOOR COUNT)",
        results,
        "Floors",
        12,
        "Floor_Count",
        SWEEP_FLOOR_COUNTS,
    )

    print("\nKey Takeaways:")
    print(
        "1. Physical Consistency: Viterbi paths stay physically valid when transitions are banded; "
        "naive snap often violates adjacency under noise."
    )
    print(
        "2. Noise: Higher sensor noise widens the timestep-accuracy gap when emissions disagree with the true floor."
    )
    print(
        "3. Dropout duration: Longer contiguous GPS outages (D>1) stress pressure/turn channels for more "
        "consecutive timesteps than i.i.d. dropout (D=1) at the same start probability."
    )
    print("=" * 80 + "\n")

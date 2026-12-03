#!/usr/bin/env python3
"""Run all unit tests and the hand-worked Viterbi verification."""

import subprocess
import sys
from pathlib import Path

from hand_worked_example import verify_hand_worked_example
from sim_config import DEFAULT_CSV_PATH


def main():
    root = Path(__file__).resolve().parent
    print("=" * 60)
    print("CHECK ALL")
    print("=" * 60)

    print("\n[1/2] unittest discover (test_*.py)...")
    subprocess.check_call(
        [sys.executable, "-m", "unittest", "discover", "-s", str(root), "-p", "test_*.py", "-v"],
        cwd=root,
    )

    print("\n[2/2] hand-worked example verification...")
    verify_hand_worked_example()
    print("Hand-worked example: OK")

    csv_path = DEFAULT_CSV_PATH
    if not csv_path.is_file():
        print("\nNote: simulation_results.csv missing — run: python main.py 100 --seed 42")
    else:
        print(f"\nFound {csv_path.name} ({sum(1 for _ in open(csv_path)) - 1} data rows)")

    print("\nAll checks passed.")
    print("Optional: python run_analysis.py to regenerate figures and docs/RESULTS.md")


if __name__ == "__main__":
    main()

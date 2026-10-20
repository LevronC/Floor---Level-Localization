#!/usr/bin/env python3
"""Phase D: run all tests and hand-worked verification before submission."""

import subprocess
import sys
from pathlib import Path

from hand_worked_example import verify_hand_worked_example


def main():
    root = Path(__file__).resolve().parent
    print("=" * 60)
    print("SUBMISSION CHECK")
    print("=" * 60)

    print("\n[1/2] unittest discover (test_*.py)...")
    subprocess.check_call(
        [sys.executable, "-m", "unittest", "discover", "-s", str(root), "-p", "test_*.py", "-v"],
        cwd=root,
    )

    print("\n[2/2] hand-worked Milestone verification...")
    verify_hand_worked_example()
    print("Hand-worked example: OK")

    csv_path = root / "simulation_results.csv"
    if not csv_path.is_file():
        print("\nNote: simulation_results.csv missing — run: python main.py 100 --seed 42")
    else:
        print(f"\nFound {csv_path.name} ({sum(1 for _ in open(csv_path)) - 1} data rows)")

    print("\n>>> Submission checks passed.")
    print("Optional: python run_analysis.py  |  see docs/SUBMISSION.md for git tag steps")


if __name__ == "__main__":
    main()

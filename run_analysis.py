"""Phase C: runtime benchmark, extra experiments, plots, and RESULTS.md from the sweep CSV."""

import sys

from extra_experiments import run_extra_experiments
from plot_results import generate_plots
from results_markdown import write_results_md
from runtime_benchmark import run_runtime_benchmark


def main():
    # --quick skips the ~30 s runtime benchmark and reuses runtime_benchmark.csv
    if "--quick" not in sys.argv:
        run_runtime_benchmark()
    run_extra_experiments()
    try:
        generate_plots()
    except SystemExit as e:
        print(e)
    write_results_md()


if __name__ == "__main__":
    main()

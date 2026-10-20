"""Phase C: runtime benchmark, plots, and RESULTS.md from existing sweep CSV."""

from plot_results import generate_plots
from results_markdown import write_results_md
from runtime_benchmark import run_runtime_benchmark


def main():
    run_runtime_benchmark()
    try:
        generate_plots()
    except SystemExit as e:
        print(e)
    write_results_md()


if __name__ == "__main__":
    main()

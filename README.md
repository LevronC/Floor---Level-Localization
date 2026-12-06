# Floor-Level Localization

[![tests](https://github.com/LevronC/Floor---Level-Localization/actions/workflows/tests.yml/badge.svg)](https://github.com/LevronC/Floor---Level-Localization/actions/workflows/tests.yml)
![Python 3](https://img.shields.io/badge/python-3-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Which floor of a parking garage is a car on?** This project infers the floor at every step of a trip from noisy, phone-style sensor readings (barometric pressure, GPS strength, turn count). It compares Viterbi decoding of a hidden Markov model against three per-step and partial baselines, and measures what reasoning over the whole sequence buys and what it costs.

![Timestep accuracy vs noise for the four decoders](figures/accuracy_vs_noise.png)

## Key results

Over 189 simulated conditions × 100 seeded trials:

- **Accuracy:** at high sensor noise, Viterbi is 18 percentage points more accurate than per-step decoding (68.3% vs 50.2%). The gain grows to 43 points when cars stay on a floor longer.
- **Cost:** with banded transitions (a car moves at most one floor per step) Viterbi is Θ(F² + TF): a one-time Θ(F²) scan of the transition matrix, then Θ(TF) per trip. That matches the baseline's Θ(TF) once the model is preprocessed (we build it once and reuse it) or whenever T ≥ F, and end to end it takes about 1.35× the baseline's time. Textbook dense Viterbi is Θ(TF²) and 11.7× slower at 64 floors.
- **Correctness:** Viterbi's output matched exhaustive search over all F^T paths on 800 random HMMs. Per-step decoding makes 27 physically impossible floor jumps per 100 steps at high noise; Viterbi makes none, by construction.

All results describe algorithm behavior under the stated simulation assumptions, not accuracy in a real garage.

## The four decoders

| Decoder | Uses | Time |
| --- | --- | --- |
| Naive snap | Current reading only | O(TF) |
| Greedy | Transition model, commits immediately | O(T + F) |
| Viterbi | Transition model + every reading, most likely whole path (MAP) | O(F² + TF) banded, O(TF²) dense |
| Posterior (forward-backward) | Most likely floor at each step given all readings (not a MAP path; can break A) | O(F² + TF) banded |

## Interactive simulator

[`simulator/index.html`](simulator/index.html) is a single-file, in-browser version of the project: a live garage animation, a Viterbi trellis, forward–backward decoding, the Monte Carlo experiment, the cost analysis and the edge cases. Its model is a line-for-line JavaScript port of `simulation.py`, `gps_dropout.py` and the decoders in `hmm_model.py`, and returns the same paths on the same readings. Open the file in a browser (no build or server needed), or use the [live version](https://cheptoyek-levi-portfolio.vercel.app/projects/floor-level-localization/).

## Quickstart

The core code and tests use only the Python standard library. Plots need matplotlib.

```bash
python -m unittest discover -p 'test_*.py'   # 38 tests, about a second
python main.py 100 --seed 42                 # main sweep -> results/simulation_results.csv
pip install -r requirements.txt              # matplotlib, for figures
python run_analysis.py                       # benchmarks, extra experiments, figures/, docs/RESULTS.md
```

`python run_submission_check.py` runs the tests and the hand-worked Viterbi example in one step.

## Repo layout

| Path | Contents |
| --- | --- |
| `hmm_model.py` | HMM, Viterbi (banded + dense), naive, greedy and posterior decoding |
| `simulation.py`, `gps_dropout.py`, `sim_config.py`, `sim_rng.py` | Garage simulator, GPS dropout, parameters, reproducible seeds |
| `main.py`, `experimental_sweep.py`, `extra_experiments.py`, `runtime_benchmark.py`, `run_analysis.py` | Experiments and benchmarks |
| `plot_results.py`, `results_markdown.py`, `sweep_report.py` | Figures and result summaries |
| `hand_worked_example.py` | 3-floor example checked by hand |
| `test_*.py` | Unit, integration, brute-force optimality, operation-count and edge-case tests |
| `results/` | Raw experiment output (CSV) |
| `figures/` | Charts used in the report and slides |
| `docs/` | [Final report (PDF)](docs/FINAL_REPORT.pdf), [algorithms](docs/ALGORITHMS.md), [simulation design](docs/SIMULATION.md), [results](docs/RESULTS.md), [references](docs/REFERENCES.md) |
| `presentation/` | [Slides (PDF)](presentation/Floor_Level_Localization.pdf) |
| `simulator/` | [Interactive simulator](simulator/index.html), one self-contained HTML file |

## Team

Built by **Levi Cheptoyek** and **Cornelius Mulyokela** for CSCI 311 Algorithms Analysis at Stetson University, Fall 2026. We worked on every component together; see the contribution statement in the [final report](docs/FINAL_REPORT.md#10-contribution-statement).

## License

[MIT](LICENSE)

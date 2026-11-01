# Floor-Level Localization

Estimate which floor a vehicle is on in a multi-level parking garage using a **Hidden Markov Model (HMM)** and **Viterbi decoding**. It is compared with a naive “snap to best observation” baseline, a greedy transition-constrained tracker, and forward-backward posterior decoding.

Evaluation uses **simulated trips** so we can study algorithm behavior under controlled noise, GPS dropout, trip length, and garage height—not claim real-world garage deployment accuracy.

## Documentation

| Doc | Contents |
|-----|----------|
| [docs/SIMULATION.md](docs/SIMULATION.md) | Generative model, sensors, noise, dropout, sweep grid, metrics |
| [docs/ALGORITHMS.md](docs/ALGORITHMS.md) | HMM, Viterbi, baselines, complexity |
| [docs/RESULTS.md](docs/RESULTS.md) | Auto-generated findings (after `run_analysis.py`) |
| [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) | Final report (also exported as `FINAL_REPORT.html` / `FINAL_REPORT.pdf` with figures embedded) |
| [docs/PRESENTATION.md](docs/PRESENTATION.md) | Slide outline + speaker split |
| [presentation/Floor_Level_Localization.pptx](presentation/Floor_Level_Localization.pptx) | 16-slide deck with speaker notes; rebuild with `cd presentation && npm install && node build_deck.js` |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | Pre-submit checklist and git tag |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Parameter rationale / citations |

## What’s in the repo

| File | Purpose |
|------|---------|
| `hmm_model.py` | HMM, Viterbi (banded + dense), naive, greedy, posterior decoding |
| `sim_config.py` | Constants, sweep grid, paths |
| `sim_rng.py` | Reproducible per-trial seeds |
| `gps_dropout.py` | GPS dropout masks |
| `simulation.py` | Trip generation, metrics |
| `main.py` | Hand-worked check + parameter sweep |
| `run_analysis.py` | Runtime benchmark, plots, `RESULTS.md` |
| `experimental_sweep.py` | Sweep + CSV (with per-cell std dev) |
| `runtime_benchmark.py` | Timing + operation counts; decoder-only vs end-to-end; banded vs dense |
| `extra_experiments.py` | Noise-ratio, model-mismatch, dwell-time, dropout-by-floor experiments |
| `plot_results.py` | Figures from CSV (matplotlib) |
| `results_markdown.py` | Writes `docs/RESULTS.md` |
| `hand_worked_example.py` | Milestone verification |
| `sweep_report.py` | Console summary tables |
| `test_hmm.py` | Unit tests (math, dropout, RNG) |
| `test_hand_worked.py` | Milestone trellis tests |
| `test_integration.py` | End-to-end sim + decode tests |
| `test_correctness.py` | Brute-force optimality, posterior marginals, op counts, baselines |
| `run_submission_check.py` | All tests + hand-worked gate |

## Requirements

- **Core:** Python 3, stdlib only (`main.py`, tests, sweep).
- **Plots:** `pip install -r requirements-plots.txt` (matplotlib).

## Reproduce results

```bash
python -m unittest discover -p 'test_*.py'

# Full sweep (default: 30 trials/cell, seed 42)
python main.py

# Report-quality Monte Carlo
python main.py 100 --seed 42

# Non-deterministic RNG
python main.py 30 --no-seed

# After simulation_results.csv exists (≈45 s; --quick skips the runtime benchmark):
python run_analysis.py

# Phase D — pre-submit gate
python run_submission_check.py
```

**Outputs**

| Artifact | Produced by |
|----------|-------------|
| `simulation_results.csv` | `main.py` (189 rows; 4 decoders, std, illegal jumps) |
| `runtime_benchmark.csv` | `run_analysis.py` |
| `noise_ratio_sweep.csv`, `model_mismatch.csv`, `dwell_sweep.csv`, `dropout_by_floor_type.csv` | `run_analysis.py` |
| `figures/*.png` | `run_analysis.py` (needs matplotlib) |
| `docs/RESULTS.md` | `run_analysis.py` |

Sweep grid: see [docs/SIMULATION.md](docs/SIMULATION.md) (`sim_config.py`).

## Export the report

```bash
cd docs
pandoc FINAL_REPORT.md --standalone --embed-resources --mathml --css report.css \
  --metadata pagetitle="Floor-Level Localization — Final Report" -o FINAL_REPORT.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --no-pdf-header-footer --print-to-pdf=FINAL_REPORT.pdf "file://$PWD/FINAL_REPORT.html"
```

## Git hooks (optional)

```bash
git config core.hooksPath .githooks
```

## Roadmap

- **Phase A–B:** documentation, dropout duration, centralized config — done  
- **Phase C:** seeds, runtime benchmarks, plots, `RESULTS.md` — done  
- **Phase D:** expanded tests, `FINAL_REPORT.md`, `PRESENTATION.md`, `run_submission_check.py` — done  
- **Phase E:** exact general-A Viterbi, greedy + posterior baselines, brute-force tests, op-count benchmark, mismatch/noise/dwell/dropout experiments — done  

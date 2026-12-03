# Simulation Design

This project evaluates **floor-level localization algorithms on synthetic data**, not on a deployed indoor positioning system. Conclusions should be read as statements about **algorithm behavior under the assumptions below**, not as claims about real parking-garage performance.

Literature context for parameter magnitudes: [REFERENCES.md](REFERENCES.md).

## Scenario

A vehicle moves through a multi-level garage. At each discrete timestep, the true floor is a hidden state. Sensors produce noisy readings that depend on the current floor. We compare:

1. **Viterbi decoding** — sequence-aware HMM inference (most likely full path)  
2. **Naive snap** — per-timestep maximum-likelihood floor (no transition model)  
3. **Greedy constrained** — online, uses the transition model, no lookahead  
4. **Posterior decoding** — forward-backward, most likely floor at each step

Ground truth paths are generated first; then observations are sampled from a generative model. Decoders never see the true path during inference.

## State space and dynamics

| Symbol | Meaning |
|--------|---------|
| \(F\) | Number of floors; states \(S = \{1, \ldots, F\}\) |
| \(T\) | Trip length (number of timesteps) |
| \(\pi\) | Initial floor distribution (default: 0.9 on floor 1, 0.1 on floor 2 if \(F \ge 2\)) |
| \(A\) | \(F \times F\) transition matrix; \(A_{ij} = P(q_{t+1}=j \mid q_t=i)\) |

**Default transition model** (`GarageSimulator` in `simulation.py`):

- Banded structure: non-zero transitions only between the same floor or adjacent floors (\(|i-j| \le 1\)).
- Interior floors: roughly 70% stay, 10% down, 20% up (exact values in code).
- End floors: 80% stay, 20% move toward the interior.

True paths are sampled as a Markov chain: draw \(q_1 \sim \pi\), then \(q_t \sim A_{q_{t-1}, \cdot}\) for \(t = 2..T\).

**Physical validity** (evaluation only): a predicted path is valid if every step changes floor by at most 1. Viterbi respects this via transitions; naive snap often violates it under noise.

## Observations (multi-channel)

Each timestep observation is a tuple `(pressure, gps, turns, is_dropout)`:

| Channel | Role | Generative model |
|---------|------|------------------|
| **Pressure** | Barometric proxy for altitude | Truncated normal on \([950, 1050]\) hPa; mean from `sim_config` (~0.36 hPa per floor) |
| **GPS signal** | Stronger on “roof” floor \(F\), weak indoors | Truncated normal on \([0, 1]\); mean 0.85 on floor \(F\), 0.10 otherwise |
| **Turn count** | Proxy for ramp maneuvering | Truncated normal on \([0, 10]\); lower mean on roof, higher on indoor floors |

**Conditional independence:** given floor \(j\), channels are sampled independently. The HMM emission likelihood is the product of per-channel densities (see `create_hmm_model`).

## Sensor noise levels

Defined in `sim_config.NOISE_SIGMAS`:

| Level | \(\sigma_P\) | \(\sigma_G\) | \(\sigma_C\) |
|-------|--------------|--------------|--------------|
| low | 0.05 | 0.05 | 0.08 |
| medium | 0.20 | 0.15 | 0.25 |
| high | 0.50 | 0.30 | 0.50 |

These tiers span favorable-to-harsh conditions relative to ~0.36 hPa per floor; see [REFERENCES.md](REFERENCES.md).

## GPS dropout (rate and duration)

Two mechanisms, selected by **`gps_dropout_duration`** (`D`):

| \(D\) | Model |
|-------|--------|
| **1** | **i.i.d. Bernoulli:** each timestep is dropout independently with probability `gps_dropout_prob` (\(p_{\text{drop}}\)). |
| **> 1** | **Fixed-length bursts:** when eligible, start a contiguous dropout of exactly \(D\) timesteps with probability \(p_{\text{drop}}\). After a burst, at least **one timestep** must be non-dropout before another burst can begin (prevents chained bursts from mimicking a longer \(D\)). |

During dropout:

- GPS reading is `0.0` and `is_dropout` is true.
- Decoder uses a **flat** GPS emission (uninformative); pressure and turns still apply.

Implementation: `generate_dropout_flags()` in `gps_dropout.py`.

**Note:** For \(D > 1\), \(p_{\text{drop}}\) is a **burst-start probability**, not the exact fraction of timesteps in dropout.

## Experimental sweep grid

All grid values live in **`sim_config.py`** (189 combinations; `sweep_cells()`):

| Factor | Values |
|--------|--------|
| Floor count \(F\) | 3, 5, 8 |
| Trip length \(T\) | 20, 50, 100 |
| GPS dropout rate \(p_{\text{drop}}\) | 0.0, 0.3, 0.6 |
| GPS dropout duration \(D\) | 1, 3, 5 |
| Noise level | low, medium, high |

When \(p_{\text{drop}} = 0\) the duration has no effect, so only \(D = 1\) is run there (3·3·(1 + 2·3)·3 = 189 distinct cells instead of 243 with 54 duplicates).

For each combination, `experimental_sweep.py` runs `num_simulations` independent trips (default **30** via `main.py`; report numbers use **100**), decodes each trip with all four decoders, and writes one row to `simulation_results.csv`, including per-decoder accuracy and sample std, `Trials`, illegal jumps per 100 steps, and the effective fraction of timesteps in dropout.

## Targeted experiments (`extra_experiments.py`)

Run by `run_analysis.py`; F = 5, T = 100, 200 paired trials per condition (all decoders see the same trips):

| Experiment | What varies | Output |
|---|---|---|
| Continuous noise | \(\sigma_P / 0.36\) hPa from 0.1 to 2.0; GPS/turn noise scaled by the same factor | `noise_ratio_sweep.csv` |
| Model mismatch | decoder's assumed noise tier; decoder's P(stay) vs true 0.7 | `model_mismatch.csv` |
| Floor dwell time | P(stay) ∈ {0.5, 0.7, 0.85, 0.95, 0.99} for both simulator and decoder | `dwell_sweep.csv` |
| Dropout by floor type | dropout rate/duration; accuracy split into roof vs indoor timesteps | `dropout_by_floor_type.csv` |

## Metrics

For true path \(q\) and predicted path \(\hat{q}\) (both length \(T\)):

| Metric | Definition |
|--------|------------|
| **Timestep accuracy** | Fraction of \(t\) with \(q_t = \hat{q}_t\) |
| **Sequence match** | 1 if entire paths equal, else 0 (per trial; averaged over trials) |
| **Physical validity** | 1 if all steps satisfy \(|\hat{q}_t - \hat{q}_{t-1}| \le 1\), else 0 |
| **Accuracy diff (%)** | \((\text{Viterbi timestep acc} - \text{Naive timestep acc}) \times 100\) |
| **Timestep std** | Sample std of per-trial timestep accuracy within each grid cell (`Vit_Timestep_Std`, `Naive_Timestep_Std`) |

## Implementation map

| Concern | Module |
|---------|--------|
| Constants + sweep grid | `sim_config.py` |
| GPS dropout mask | `gps_dropout.py` |
| Trip generation, emissions | `simulation.py` |
| Viterbi + naive decode | `hmm_model.py` |
| Sweep + CSV | `experimental_sweep.py` |
| Console summary tables | `sweep_report.py` |
| Reproducible RNG | `sim_rng.py` |
| Runtime timing | `runtime_benchmark.py` |
| Plots + RESULTS.md | `run_analysis.py`, `plot_results.py`, `results_markdown.py` |
| Discrete toy verification (hand-worked example) | `hand_worked_example.py` |

## Assumptions and limitations (for reports)

1. **Simulated sensors** — simplified physics; no IMU fusion, map, or BLE/Wi-Fi.  
2. **Known model** — in the main sweep the HMM uses the simulator's exact \(\pi\), \(A\), and emissions; `model_mismatch.csv` measures what happens when the noise level or \(A\) is wrong.  
3. **Floor changes are frequent** — the default \(A\) changes floor every ~4 steps on average, which is unfavorable to Viterbi; `dwell_sweep.csv` shows the effect of longer stays.  
4. **No pressure drift** — pressure is absolute with a known reference; real barometers drift with weather.  
5. **Discrete time** — one floor label per step; no continuous motion within a ramp.  
6. **Dropout** — burst starts are Bernoulli and independent of the floor (outages are not more likely indoors).  
7. **Randomness** — by default `main.py` seeds Monte Carlo trials via `sim_rng.py` (master seed **42**; override with `--seed` or disable with `--no-seed`).

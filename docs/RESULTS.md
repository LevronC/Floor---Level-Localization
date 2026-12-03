# Experimental Results (auto-generated)

_Generated: 2026-12-03 18:13 UTC by `run_analysis.py`_

Scope: **simulated** garage trips only. See [SIMULATION.md](SIMULATION.md) for assumptions. Decoders: Viterbi (MAP path), Posterior (forward-backward max-marginal), Greedy (online, transition-constrained, no lookahead), Naive (per-step argmax emission).

## 1. Main sweep: when does sequence decoding beat naive snap?

189 grid cells x 100 seeded trials each (`simulation_results.csv`). Values are means over cells; ± is a 95% confidence interval over Monte Carlo trials.

| Noise tier | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |
|------------|---------|-----------|--------|-------|-----------------|
| low | 100.0% ± 0.0 | 100.0% ± 0.0 | 100.0% ± 0.0 | 100.0% ± 0.0 | +0.0 pp |
| medium | 88.9% ± 0.2 | 89.3% ± 0.2 | 82.0% ± 0.2 | 77.3% ± 0.2 | +11.7 pp |
| high | 68.3% ± 0.3 | 70.5% ± 0.3 | 49.2% ± 0.4 | 50.2% ± 0.3 | +18.1 pp |

**Largest single-cell gap:** +25.1 pp (F=8, T=50, p_drop=0.3, D=5, noise=high).

- The **low** tier is too easy to separate the decoders (every method is ~100%). Section 5 replaces the three tiers with a continuous noise sweep.
- **Posterior (forward-backward) decoding** scores slightly higher than Viterbi on *timestep* accuracy. That is expected: it maximizes the expected number of correct timesteps, while Viterbi maximizes the probability of the whole path.
- **Greedy** uses the same transition model as Viterbi but commits immediately. It sits between naive and Viterbi at medium noise and falls to naive-level at high noise, showing that the benefit comes from *global* optimization, not merely from knowing A.

## 2. Physical validity

Viterbi and greedy can only follow transitions with A > 0, so with a banded A their paths are valid **by construction** (a structural guarantee, not an experimental finding). The measurable question is how often the other decoders break the constraint:

| Noise tier | Naive: paths fully valid | Naive: illegal jumps / 100 steps | Posterior: paths fully valid | Posterior: illegal jumps / 100 steps |
|---|---|---|---|---|
| low | 99.7% | 0.007 | 100.0% | 0.000 |
| medium | 14.7% | 6.829 | 100.0% | 0.000 |
| high | 0.9% | 27.129 | 99.8% | 0.004 |

## 3. GPS dropout duration (main sweep, cells with p_drop > 0)

For D > 1, `p_drop` is a burst-*start* probability, so longer bursts also mean more time without GPS. The effective dropout fraction is reported so the two effects are not confused.

| Duration D | Effective dropout fraction | Viterbi acc | Naive acc |
|------------|----------------------------|-------------|-----------|
| 1 (i.i.d.) | 45.0% | 86.0% | 76.1% |
| 3 (bursts) | 56.0% | 85.5% | 75.6% |
| 5 (bursts) | 67.6% | 85.1% | 74.9% |

### Why dropout barely moves the averages (`dropout_by_floor_type.csv`)

In the simulator GPS strength (and turn count) only distinguishes the **roof** from indoor floors; only pressure separates indoor floors from each other. So dropout should mainly cost roof accuracy. F=5, T=100, 200 paired trials per row:

| Noise | p_drop | D | Time without GPS | Viterbi roof | Viterbi indoor | Naive roof | Naive indoor |
|---|---|---|---|---|---|---|---|
| medium | 0.0 | 1 | 0.0% | 99.9% | 87.6% | 99.7% | 73.9% |
| medium | 0.3 | 1 | 29.8% | 98.2% | 87.2% | 97.0% | 73.2% |
| medium | 0.3 | 5 | 59.3% | 97.1% | 86.4% | 94.7% | 71.6% |
| medium | 0.6 | 1 | 59.8% | 96.5% | 86.6% | 94.3% | 71.3% |
| medium | 0.6 | 5 | 75.2% | 96.1% | 85.7% | 92.9% | 70.2% |
| medium | 1.0 | 1 | 100.0% | 93.8% | 85.9% | 90.5% | 70.3% |
| high | 0.0 | 1 | 0.0% | 91.8% | 66.2% | 86.3% | 43.6% |
| high | 0.3 | 1 | 29.9% | 89.9% | 63.9% | 81.9% | 40.9% |
| high | 0.3 | 5 | 59.9% | 86.0% | 61.5% | 77.6% | 39.4% |
| high | 0.6 | 1 | 59.7% | 86.2% | 60.6% | 76.7% | 38.3% |
| high | 0.6 | 5 | 75.1% | 82.2% | 61.0% | 73.2% | 38.1% |
| high | 1.0 | 1 | 100.0% | 81.8% | 57.2% | 71.4% | 35.7% |

Rows with the same time without GPS (p=0.3, D=5 vs p=0.6, D=1: both ~60%) give nearly the same accuracy, so under this model **what matters is how much of the trip lacks GPS, not how the outages are grouped**. That follows from the decoder treating dropout as a flat (uninformative) GPS likelihood at each step independently.

## 4. Computational cost (`runtime_benchmark.csv`)

Per-trip time at T=400 (best of 3 timed batches). **Operation counts** are exact and are what the asymptotic claims rest on; timings are supporting evidence only.

| F | Emission evals (all decoders) | Viterbi transition checks (banded) | (dense) | Decoder-only: naive ms | Viterbi ms | dense ms | dense / banded | End-to-end: naive ms | Viterbi ms | Viterbi / naive |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 1,200 | 2,793 | 3,591 | 0.07 | 0.43 | 0.50 | 1.1x | 1.14 | 1.50 | 1.32x |
| 8 | 3,200 | 8,778 | 25,536 | 0.14 | 1.15 | 2.33 | 2.0x | 2.95 | 3.99 | 1.35x |
| 16 | 6,400 | 18,354 | 102,144 | 0.25 | 2.31 | 7.85 | 3.4x | 5.90 | 8.04 | 1.36x |
| 32 | 12,800 | 37,506 | 408,576 | 0.47 | 4.61 | 28.35 | 6.1x | 11.59 | 15.95 | 1.38x |
| 64 | 25,600 | 75,810 | 1,634,304 | 0.88 | 9.19 | 107.12 | 11.7x | 23.88 | 32.66 | 1.37x |

- Banded Viterbi does (T−1)(3F−2) transition checks, dense Viterbi (T−1)F². Their measured ratio grows roughly linearly in F, as predicted.
- With emissions excluded, banded Viterbi is a roughly constant ~6–10x slower than naive (both O(TF); Viterbi's constant covers up to 3 predecessor checks, logs, and the trellis).
- End to end, both decoders must evaluate all T·F emissions, which dominate the cost, so Viterbi is only ~1.3–1.4x slower than naive in practice.

## 5. Continuous noise sweep (`noise_ratio_sweep.csv`)

Noise ratio = σ_P / 0.36 hPa (pressure noise relative to one floor of pressure); GPS and turn noise scale by the same factor. F=5, T=100, p_drop=0.3, D=3, 200 paired trials (± = 95% CI).

| Noise ratio | Viterbi | Posterior | Greedy | Naive | Naive illegal jumps / 100 |
|---|---|---|---|---|---|
| 0.1 | 100.0% ± 0.0 | 100.0% ± 0.0 | 100.0% ± 0.0 | 100.0% ± 0.0 | 0.0 |
| 0.2 | 99.8% ± 0.1 | 99.8% ± 0.1 | 99.6% ± 0.1 | 99.4% ± 0.1 | 0.2 |
| 0.3 | 97.8% ± 0.2 | 97.8% ± 0.2 | 96.3% ± 0.3 | 94.5% ± 0.3 | 1.6 |
| 0.4 | 95.4% ± 0.4 | 95.4% ± 0.4 | 91.8% ± 0.6 | 88.2% ± 0.5 | 3.8 |
| 0.5 | 91.4% ± 0.5 | 91.8% ± 0.5 | 86.1% ± 0.8 | 81.1% ± 0.7 | 5.8 |
| 0.6 | 88.8% ± 0.7 | 89.2% ± 0.6 | 81.4% ± 1.0 | 75.8% ± 0.8 | 8.4 |
| 0.8 | 82.4% ± 0.8 | 83.2% ± 0.7 | 72.0% ± 1.1 | 66.1% ± 0.9 | 13.9 |
| 1.0 | 77.1% ± 1.0 | 78.0% ± 1.0 | 63.2% ± 1.5 | 58.1% ± 0.9 | 19.7 |
| 1.25 | 69.7% ± 1.1 | 71.6% ± 1.0 | 52.9% ± 1.5 | 50.7% ± 0.9 | 26.7 |
| 1.5 | 65.4% ± 1.2 | 67.2% ± 1.1 | 45.4% ± 1.6 | 45.7% ± 0.9 | 31.9 |
| 2.0 | 56.2% ± 1.3 | 59.1% ± 1.2 | 24.7% ± 1.6 | 38.3% ± 0.9 | 39.4 |

## 6. Model mismatch (`model_mismatch.csv`)

Every other experiment gives the decoder the simulator's exact parameters. Here the decoder is deliberately wrong. Same trips across rows of a block (paired), 200 trials, F=5, T=100.

| Mismatch | True | Decoder assumes | Viterbi | Posterior | Greedy | Naive |
|---|---|---|---|---|---|---|
| noise | low | low ✓ | 100.0% | 100.0% | 100.0% | 100.0% |
| noise | low | medium | 96.9% | 97.5% | 87.4% | 100.0% |
| noise | low | high | 84.1% | 85.6% | 18.9% | 100.0% |
| noise | medium | low | 84.6% | 84.6% | 81.1% | 78.7% |
| noise | medium | medium ✓ | 89.8% | 90.2% | 83.7% | 78.9% |
| noise | medium | high | 80.4% | 83.3% | 37.9% | 78.0% |
| noise | high | low | 59.0% | 59.0% | 55.3% | 50.4% |
| noise | high | medium | 64.8% | 65.2% | 59.6% | 51.4% |
| noise | high | high ✓ | 70.6% | 72.4% | 52.5% | 51.9% |
| transition (medium noise) | stay=0.7 | stay=0.33 | 80.9% | 82.7% | 78.3% | 75.5% |
| transition (medium noise) | stay=0.7 | stay=0.50 | 86.5% | 86.6% | 81.8% | 75.5% |
| transition (medium noise) | stay=0.7 | stay=0.70 ✓ | 88.2% | 88.3% | 82.0% | 75.5% |
| transition (medium noise) | stay=0.7 | stay=0.90 | 86.0% | 86.5% | 73.7% | 75.5% |
| transition (medium noise) | stay=0.7 | stay=0.98 | 82.3% | 83.0% | 60.8% | 75.5% |
| transition (high noise) | stay=0.7 | stay=0.33 | 56.1% | 63.4% | 53.8% | 47.4% |
| transition (high noise) | stay=0.7 | stay=0.50 | 65.9% | 67.7% | 58.5% | 47.4% |
| transition (high noise) | stay=0.7 | stay=0.70 ✓ | 67.3% | 69.3% | 50.6% | 47.4% |
| transition (high noise) | stay=0.7 | stay=0.90 | 62.6% | 65.9% | 15.8% | 47.4% |
| transition (high noise) | stay=0.7 | stay=0.98 | 57.2% | 59.8% | 7.9% | 47.4% |

✓ = decoder matches the simulator. Viterbi loses accuracy under every mismatch but stays above naive in every row with medium or high true noise. Greedy is fragile: an over-sticky A traps it on one floor because it can never revise an earlier choice. Assuming *more* noise than there is makes the decoder over-trust A: with true=low, assumed=high, Viterbi falls *below* naive, which never uses A. The sequence model only pays off when its assumptions are roughly right.

## 7. How much is the transition model worth? (`dwell_sweep.csv`)

True and decoder A share P(stay); expected time on a floor is 1/(1−P(stay)) steps.

| Noise | P(stay) | Expected dwell (steps) | Viterbi | Naive | Viterbi − Naive |
|---|---|---|---|---|---|
| medium | 0.5 | 2.0 | 86.8% | 77.4% | +9.4 pp |
| medium | 0.7 | 3.33 | 88.3% | 76.9% | +11.4 pp |
| medium | 0.85 | 6.67 | 92.7% | 74.9% | +17.8 pp |
| medium | 0.95 | 20.0 | 96.0% | 72.0% | +24.0 pp |
| medium | 0.99 | 100.0 | 99.2% | 74.4% | +24.8 pp |
| high | 0.5 | 2.0 | 63.5% | 48.5% | +15.0 pp |
| high | 0.7 | 3.33 | 67.3% | 48.2% | +19.1 pp |
| high | 0.85 | 6.67 | 71.1% | 45.1% | +26.0 pp |
| high | 0.95 | 20.0 | 82.4% | 43.4% | +39.1 pp |
| high | 0.99 | 100.0 | 94.7% | 51.9% | +42.8 pp |

Naive ignores A, so its accuracy barely changes; Viterbi's gain grows with dwell time because each floor visit gives it more consecutive observations to pool. The default simulator (P(stay) ≈ 0.7–0.8, a floor change every ~4 steps) is close to the *least* favorable end of this range for Viterbi.

## 8. Barometric drift (`pressure_drift.csv`)

Pressure readings get a drift that grows linearly from 0 to the stated total by the end of the trip (sign alternating by trial); the decoder still assumes the fixed reference. F=5, T=100, p_drop=0.3, D=3, 200 paired trials, same trips at every drift level.

| Noise | Drift at end (hPa) | (floors) | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |
|---|---|---|---|---|---|---|---|
| medium | 0.0 | 0.0 | 89.6% | 89.9% | 83.4% | 78.0% | +11.6 pp |
| medium | 0.09 | 0.25 | 87.9% | 88.3% | 82.5% | 77.3% | +10.7 pp |
| medium | 0.18 | 0.5 | 84.7% | 84.9% | 79.6% | 74.9% | +9.8 pp |
| medium | 0.36 | 1.0 | 74.4% | 74.5% | 71.0% | 68.0% | +6.4 pp |
| medium | 0.72 | 2.0 | 58.0% | 57.9% | 54.2% | 55.0% | +3.0 pp |
| high | 0.0 | 0.0 | 68.7% | 70.9% | 51.6% | 50.1% | +18.6 pp |
| high | 0.09 | 0.25 | 68.1% | 70.4% | 51.4% | 50.2% | +17.9 pp |
| high | 0.18 | 0.5 | 67.1% | 69.0% | 51.4% | 50.0% | +17.1 pp |
| high | 0.36 | 1.0 | 62.6% | 63.9% | 50.3% | 49.0% | +13.6 pp |
| high | 0.72 | 2.0 | 51.8% | 52.1% | 46.2% | 45.6% | +6.3 pp |

## 9. Limitations

- Simulated sensors; conclusions describe **algorithm behavior under the stated assumptions**, not deployed garage accuracy.
- Pressure is absolute with a known reference; real barometers drift with weather by several hPa per day. Section 8 measures the effect of uncorrected drift; no drift correction is implemented.
- GPS dropout is independent of the floor (it is not more likely indoors), and is modeled as a flat GPS likelihood.
- No map, BLE, or IMU fusion; one floor label per discrete timestep.

## 10. Figures

`figures/`: `accuracy_vs_noise.png`, `validity_vs_noise.png`, `accuracy_gain_vs_trip_length.png`, `runtime_dp_only.png`, `runtime_end_to_end.png`, `noise_ratio_accuracy.png`, `model_mismatch_transition.png`, `dwell_gain.png`, `dropout_roof_vs_indoor.png`, `pressure_drift.png`.

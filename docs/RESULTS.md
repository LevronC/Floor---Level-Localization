# Experimental Results (auto-generated)

_Generated: 2026-10-20 03:21 UTC_

Scope: **simulated** garage trips only. See [SIMULATION.md](SIMULATION.md) for assumptions.

## 1. When does Viterbi beat naive snap?

**Information:** Viterbi uses transition constraints and the full observation sequence; naive snap uses only the current timestep emission. The largest average timestep-accuracy gaps appear under **high noise** and longer trips where local mistakes compound.

| Noise (avg over sweep) | Viterbi acc | Naive acc | Gap (pp) |
|------------------------|-------------|-----------|----------|
| low | 100.0% | 100.0% | +0.0 |
| medium | 88.8% | 77.5% | +11.3 |
| high | 68.9% | 50.8% | +18.1 |

**Largest single-cell gap:** +40.00 pp (F=8, T=20, p_drop=0.3, D=1, noise=high).

## 2. Physical validity

- Viterbi physical validity (mean over sweep): **100.0%**
- Naive physical validity (mean over sweep): **39.5%**

Naive snap often produces illegal floor jumps when emissions are ambiguous; Viterbi stays on banded transitions by construction.

## 3. GPS dropout duration

| Duration D | Viterbi acc | Naive acc |
|------------|-------------|-----------|
| i.i.d. | 86.0% | 76.2% |
| 3-step burst | 86.3% | 76.2% |
| 5-step burst | 85.3% | 75.8% |

## 4. Computational cost

Wall-clock decode time per trip (see `runtime_benchmark.csv`). Viterbi is ~**1.47×** slower than naive at most in the benchmark grid (F=3, T=20). Both scale roughly linearly in trip length and floor count for this implementation.

## 5. Limitations

- Simulated sensors and **known** HMM parameters (no model mismatch experiment yet).
- GPS dropout uses Bernoulli (D=1) or fixed bursts with cooldown (D>1).
- Flat GPS likelihood during dropout; no map, BLE, or IMU fusion.
- Conclusions describe **algorithm behavior under stated assumptions**, not deployed garage accuracy.

## 6. Figures

After `python run_analysis.py`: `figures/accuracy_vs_noise.png`, `validity_vs_noise.png`, `accuracy_gain_vs_trip_length.png`.

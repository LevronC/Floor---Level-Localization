# Floor-Level Localization via HMM and Viterbi Decoding

**Course:** _[fill in]_  
**Team:** Levi Cheptoyek, Cornelius Mulyokela  
**Date:** _[fill in]_  
**Repository:** https://github.com/LevronC/Floor---Level-Localization

---

## Abstract

We study floor-level localization in a multi-level parking garage using **simulated** sensor streams. A hidden Markov model (HMM) with **Viterbi decoding** estimates the most likely floor sequence; a **naive snap** baseline picks the best floor independently at each timestep. We systematically vary sensor noise, GPS dropout rate and burst duration, trip length, and number of floors. Viterbi maintains **100% physically valid** paths (adjacent-floor transitions) in our sweep, while naive snap falls to roughly **40%** validity on average when noise is high. Timestep accuracy favors Viterbi by up to **~18 percentage points** in high-noise regimes, at a **~1.4×** runtime cost versus naive decoding. **Conclusions apply to algorithm behavior under our simulation assumptions**, not to deployed garage hardware.

---

## 1. Introduction

Drivers in structured parking garages often lose reliable GNSS fixes; barometric and motion-related cues can hint at vertical movement. We do **not** claim a production indoor positioning system. Instead, we compare two decoding strategies under a **documented generative simulator** so we can answer:

1. **Information:** What does sequence-aware Viterbi use that naive snap ignores?  
2. **Cost:** What extra computation does that require?  
3. **Benefit:** Under which simulated conditions is the gap meaningful?

**Contributions:** from-scratch HMM/Viterbi implementation (Python stdlib), multi-channel simulator with GPS dropout bursts, 243-cell experimental grid, physical-validity metric, reproducible seeds, runtime benchmarks, and analysis artifacts (`docs/RESULTS.md`, `figures/`).

---

## 2. Background and related work

Hidden Markov models represent latent floor states with Markov transitions and noisy observations. **Viterbi decoding** finds the maximum a posteriori state path in \(O(TF)\) time for \(T\) timesteps and \(F\) floors (see [ALGORITHMS.md](ALGORITHMS.md)).

Barometric aiding on smartphones can resolve floor-level changes when vertical separation is a few meters ([REFERENCES.md](REFERENCES.md); Bordonaro et al.; Xia et al. survey). GNSS is often degraded indoors (Liu et al. survey). Our pressure and GPS channels abstract these ideas with tunable noise.

---

## 3. Simulation methodology

Full detail: [SIMULATION.md](SIMULATION.md). Summary:

- **States:** floors \(1..F\); banded transition matrix (stay or ±1 floor).  
- **Observations:** pressure (hPa), GPS strength \([0,1]\), turn count; truncated Gaussian emissions.  
- **GPS dropout:** Bernoulli per step (\(D=1\)) or fixed-length bursts (\(D \in \{3,5\}\)) with cooldown.  
- **Sweep:** \(F \in \{3,5,8\}\), \(T \in \{20,50,100\}\), \(p_{\text{drop}} \in \{0,0.3,0.6\}\), noise \(\in\) {low, medium, high}, 243 cells, Monte Carlo trials with seed **42** by default.

**Assumptions:** known model parameters, no map/IMU fusion, discrete timesteps. **Not** calibrated to a specific garage.

---

## 4. Algorithms

See [ALGORITHMS.md](ALGORITHMS.md).

| | Naive snap | Viterbi |
|---|------------|---------|
| Uses transitions | No | Yes |
| Uses full sequence | No | Yes (DP) |
| Time (this code) | \(O(TF)\) | \(O(TF)\) with small constant |
| Space | \(O(T)\) | \(O(TF)\) trellis |

**Hand-worked check:** discrete 3-floor example; Viterbi path `[1,2,2]` vs naive `[1,3,2]` (illegal jump). Implemented in `hand_worked_example.py` and `test_hand_worked.py`.

---

## 5. Experimental design

- **Metrics:** timestep accuracy, exact sequence match, physical validity, accuracy gap (pp).  
- **Uncertainty:** per-cell sample std (`Vit_Timestep_Std`, `Naive_Timestep_Std`) over Monte Carlo trials.  
- **Reproducibility:** `python main.py 100 --seed 42` then `python run_analysis.py`.  
- **Validation:** `python run_submission_check.py` runs all unit/integration tests.

---

## 6. Results

Auto-generated tables: [RESULTS.md](RESULTS.md) (refresh after each sweep). Highlights from the current seeded run:

- **Noise:** largest average accuracy gap under **high** noise; low noise often ties both decoders.  
- **Validity:** Viterbi **100%** valid paths sweep-wide; naive validity drops sharply with noise.  
- **Runtime:** Viterbi ~**1.4–1.5×** naive per trip (`runtime_benchmark.csv`).  
- **Figures:** `figures/accuracy_vs_noise.png`, `validity_vs_noise.png`, `accuracy_gain_vs_trip_length.png`.

---

## 7. Discussion

**When Viterbi wins:** ambiguous emissions and longer trips where naive local decisions break global consistency. **When naive is adequate:** low noise and short trips where emissions alone identify the floor.

**Professor-aligned takeaway:** the sequence model exploits **transition structure**; cost is modest extra DP work; benefit is largest when observations alone are misleading.

**Limitations:** simulation-only; flat GPS likelihood on dropout; no model mismatch; no real traces.

---

## 8. Conclusion

We implemented and evaluated HMM-Viterbi floor tracking against a naive baseline on reproducible synthetic data. Viterbi improves timestep accuracy and guarantees physically plausible paths under banded transitions, with sub-millisecond decode times and a small constant-factor slowdown versus naive snap. Future work: model mismatch, richer dropout models, additional baselines, optional real sensor logs.

---

## 9. References

See [REFERENCES.md](REFERENCES.md).

## Appendix A — How to reproduce

```bash
python run_submission_check.py
python main.py 100 --seed 42
python run_analysis.py
```

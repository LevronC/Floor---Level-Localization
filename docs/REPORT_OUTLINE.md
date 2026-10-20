# Final Report Outline

Use this skeleton for the course write-up. Section titles map to the professor’s feedback: **simulation documentation**, **algorithm understanding**, and **comparison at the center** (information, cost, when it helps).

---

## 1. Title & team

- Project title: Floor-Level Localization via HMM / Viterbi  
- Names, course, date  

## 2. Abstract (150–250 words)

- Problem: infer floor sequence in a multi-level garage from noisy sensors.  
- Approach: simulated data; HMM + Viterbi vs naive per-step baseline.  
- Main result: one sentence on **when** sequence decoding wins (noise, dropout, trip length)—fill after Phase C analysis.  
- Scope: conclusions about **algorithms under stated simulation assumptions**, not real-world deployment claims.

## 3. Introduction

- Motivation (parking, navigation) without overclaiming real GPS-in-garage accuracy.  
- Research question (professor-aligned):  
  - What does the sequence-aware method use that the baseline does not?  
  - What computational cost does that add?  
  - Under what simulated conditions is the benefit meaningful?  
- Contributions: custom implementation, systematic sweep, physical-validity metric.

## 4. Background

- Hidden Markov models (brief).  
- MAP path decoding / Viterbi (reference `docs/ALGORITHMS.md`).  
- Related work: use [REFERENCES.md](REFERENCES.md) for barometric / indoor GNSS context.  

## 5. Simulation methodology

- **Primary source:** `docs/SIMULATION.md` — paste/adapt into report prose.  
- Include: state space, transitions, sensors, noise table, dropout model, sweep grid.  
- Explicit **assumptions and limitations** subsection.  
- Note planned or completed extensions (e.g. dropout duration in Phase B).

## 6. Algorithms

- HMM definition (\(\pi, A, b\)).  
- Naive snap pseudocode or equation.  
- Viterbi recurrence + log-space + backtracking.  
- Hand-worked toy example (figure or table from `hand_worked_example.py`).  
- **Complexity:** time/space table (`docs/ALGORITHMS.md`); optional measured timings (**Phase C**).

## 7. Experimental design

- Factors: \(F\), \(T\), \(p_{\text{drop}}\), noise level.  
- Trials per cell (`num_simulations`), metrics (timestep acc, sequence match, physical validity).  
- How to reproduce: point to README + `simulation_results.csv`.  
- Random seeds / statistics (**Phase C**): mean, variance, or confidence intervals.

## 8. Results

- Summary tables (from CSV or generated plots).  
- Subsections aligned with professor questions:  
  1. **Information:** validity vs accuracy; example illegal naive paths.  
  2. **Cost:** asymptotic + runtime plots (**Phase C**).  
  3. **Conditions:** high noise, dropout, long trips, more floors—where gap grows or shrinks.  
- Figures: line/bar charts (Phase C: `figures/`).

## 9. Discussion

- Interpret results under simulation assumptions only.  
- Why Viterbi maintains physical validity when transitions are banded.  
- When naive is “good enough” (e.g. low noise, short trips).  
- Model mismatch and realism limits.

## 10. Conclusion

- Answer the three comparison questions in plain language.  
- Future work: dropout duration, model mismatch, extra baselines, real traces if ever available.

## 11. References

- Course materials + indoor positioning papers (Phase B).  

## 12. Appendix (optional)

- Sample CSV rows.  
- Extra trellis diagram.  
- Link to GitHub repository.

---

## Presentation checklist (both teammates)

Each person should be able to present one of:

- Simulation generative model and sweep (**A / SIMULATION**).  
- Viterbi vs naive on whiteboard (**ALGORITHMS** + hand-worked example).  
- Results slide with “when it wins” (**Results**).  

## Document index in this repo

| File | Use in report |
|------|----------------|
| `docs/SIMULATION.md` | Section 5 (+ limitations) |
| `docs/ALGORITHMS.md` | Section 6 (+ complexity) |
| `docs/REPORT_OUTLINE.md` | This file — structure only |
| `simulation_results.csv` | Section 8 tables |
| `hand_worked_example.py` | Section 6 figure / verification |

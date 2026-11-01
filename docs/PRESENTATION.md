# Presentation Guide (≈10–12 minutes)

Use this deck outline for class. **Split speaking** so both teammates demonstrate understanding (professor requirement).

**Demo command (live or screenshot):**

```bash
python run_submission_check.py
python main.py 5 --seed 42
```

**Figures to show:** `figures/accuracy_vs_noise.png`, `figures/validity_vs_noise.png`.

---

## Slide 1 — Title

- Floor-Level Localization with HMM + Viterbi  
- **Levi Cheptoyek**, **Cornelius Mulyokela** — course, date  
- *Speaker: either*

## Slide 2 — Problem & scope

- Goal: infer floor sequence in a multi-level garage  
- **Simulated study** — algorithm comparison, not product deployment  
- *Speaker: either*

## Slide 3 — Research questions (professor framing)

1. What extra **information** does Viterbi use vs naive snap?  
2. What **computational cost**?  
3. When is the benefit **meaningful** in our sweep?  
- *Speaker: Levi Cheptoyek*

## Slide 4 — Simulation (30 sec diagram)

- Hidden floor → noisy pressure, GPS, turns  
- Banded transitions (±1 floor)  
- GPS dropout: rate + burst duration \(D\)  
- Point to [SIMULATION.md](SIMULATION.md)  
- *Speaker: Levi Cheptoyek*

## Slide 5 — Algorithms

- HMM: \(\pi\), \(A\), emissions  
- **Naive:** argmax emission each step  
- **Viterbi:** best full path (log-space DP)  
- *Speaker: Cornelius Mulyokela — whiteboard one recurrence if allowed*

## Slide 6 — Hand-worked toy example

- Obs: Low → High → Mid  
- Viterbi: `[1,2,2]` ✓ valid  
- Naive: `[1,3,2]` ✗ jump 1→3  
- *Speaker: Cornelius Mulyokela*

## Slide 7 — Metrics

- Timestep accuracy, sequence match, **physical validity**  
- 189-cell grid × 100 trials; seed 42; 95% CIs; four decoders  
- *Speaker: Levi Cheptoyek*

## Slide 8 — Results: noise & validity

- Show `accuracy_vs_noise.png` and `validity_vs_noise.png`  
- Viterbi validity ~100%; naive drops under noise  
- *Speaker: Levi Cheptoyek*

## Slide 9 — Results: cost

- `runtime_benchmark.csv`: ~1.35× naive end to end; ~6–10× on decoder work alone; dense O(TF²) up to 11.7× slower than banded  
- Show `figures/runtime_dp_only.png`  
- Big-O: both \(O(TF)\) with different constants / space  
- *Speaker: Cornelius Mulyokela*

## Slide 10 — When Viterbi wins

- High noise, longer trips, ambiguous GPS/pressure  
- Dropout duration stresses non-GPS channels  
- Pull one bullet from [RESULTS.md](RESULTS.md)  
- *Speaker: Cornelius Mulyokela*

## Slide 11 — Limitations & honesty

- Sim-only; known model; no real garage validation  
- Conclusions = **under stated assumptions**  
- *Speaker: either*

## Slide 12 — Q&A / repo

- GitHub link, `run_submission_check.py`, `docs/FINAL_REPORT.md`  
- *Both ready for questions on Viterbi recurrence and simulator*

---

## Rehearsal checklist

- [ ] Levi Cheptoyek: simulation + results slides without reading code verbatim  
- [ ] Cornelius Mulyokela: Viterbi vs naive + hand-worked example from memory  
- [ ] Both: answer “why not use a library?” → we implement to explain correctness & complexity  
- [ ] Run tests once before presenting  

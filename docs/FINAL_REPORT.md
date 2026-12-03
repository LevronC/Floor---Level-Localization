# Floor-Level Localization: Sequence-Aware HMM Decoding vs. Per-Step Baselines

**Final technical report**  
**Course:** CSCI 311 Algorithms Analysis, Fall 2026  
**Team:** Levi Cheptoyek, Cornelius Mulyokela  
**Date:** December 4, 2026  
**Repository:** `github.com/LevronC/Floor---Level-Localization` (tag `v1.0-submission`)

---

## Summary

We study how to infer which level of a multi-level parking garage a vehicle is on, at every time step of a trip, from noisy simulated sensor readings. We model the problem as a hidden Markov model (HMM) and compare four decoders that use progressively more information: **naive snap** (the most likely floor for each reading alone), **greedy** tracking (adds the transition model, no lookahead), **Viterbi** decoding (a maximum a posteriori, or MAP, *path*: the single most probable floor sequence) and **posterior** decoding (the most probable floor *at each step separately*, given all readings). A MAP path and a sequence of best per-step predictions are different objects: Section 5.4 gives a three-step input on which they disagree and the per-step answer is physically impossible.

On every nonempty input, Viterbi terminates. It returns a MAP path whenever some floor sequence has positive probability, and otherwise reports that no feasible path exists, without ever reading an unset back-pointer. With a banded transition matrix (a car moves at most one floor per step), Viterbi costs $\Theta(F^2 + TF)$ time: $\Theta(F^2)$ to read the $F \times F$ matrix and build the predecessor lists, plus exactly $(T-1)(3F-2)$ transition checks. Naive snap costs $\Theta(TF)$ with no setup. The two therefore have the same order only when the matrix has already been processed (our implementation builds the lists once per model and reuses them across trips) or when $T \ge F$, which holds in every experiment. A dense matrix costs $\Theta(TF^2)$. Viterbi's auxiliary space is $\Theta(TF)$ for its tables, plus $\Theta(F)$ for banded or $\Theta(F^2)$ for dense predecessor lists.

Over 189 simulated conditions × 100 trials, Viterbi's time-step accuracy is 18.1 percentage points (pp) above naive snap in the high-noise cells (68.3% vs 50.2%), and end to end it takes about 1.35× naive's time. Under high noise only 0.9% of naive paths are physically possible; Viterbi paths always are, by construction. Targeted experiments show that the gain comes from optimizing the whole path, grows when vehicles stay on a floor longer, shrinks when the decoder's model is wrong, and shrinks as an uncorrected barometric drift grows. All conclusions describe algorithm behaviour under our stated simulation assumptions, not real-garage performance.

## Notation

**Table 1.** Symbols used throughout the report. Each matches a name in the code (`hmm_model.py`, `simulation.py`).

| Symbol | Meaning | In the code |
|----------------------|--------------------------------------------------|----------------------------|
| $F$ | number of floors; floors are $S = \{1, \dots, F\}$, floor $F$ is the roof | `num_floors` |
| $T$ | number of time steps (readings) in a trip | `len(observations)` |
| $q_t$, $\hat q_t$ | true floor at time $t$; decoded floor at time $t$ | `true_path`, `path` |
| $o_t = (P_t, G_t, C_t, d_t)$ | reading at time $t$: pressure (hPa), GPS strength in $[0, 1]$, turn count, dropout flag | `(P, G, C, is_dropout)` |
| $\lambda = (\pi, A, b)$ | the HMM: start distribution, transition matrix, emission densities | `HMM(F, pi, A, ...)` |
| $\pi_j$, $A_{ij}$ | $P(q_1 = j)$; $P(q_t = j \mid q_{t-1} = i)$ | `pi[j-1]`, `A[i-1][j-1]` |
| $b_j(o)$ | likelihood of reading $o$ on floor $j$ (used as $\log b_j(o)$) | `log_b(j, o)` |
| $N(j)$ | predecessors of $j$: $\{i : A_{ij} > 0\}$; $\lvert N(j)\rvert \le 3$ when $A$ is banded | `get_predecessors(j)` |
| $\delta_t(j)$, $\psi_t(j)$ | best log-score of a path ending on $j$ at $t$; its back-pointer | `delta[t][j]`, `psi[t][j]` |
| NIL | "no back-pointer": no predecessor of $j$ has a finite score | `None` |
| NO-FEASIBLE-PATH | result when every floor sequence has probability 0 | `NoFeasiblePathError` |
| $\hat\alpha_t, \hat\beta_t, c_t, \gamma_t(j)$ | scaled forward / backward values, scale factor, posterior $P(q_t = j \mid o_{1:T})$ | `alpha`, `beta`, `scale`, `gamma` |
| $\sigma_P, \sigma_G, \sigma_C$ | noise standard deviations of pressure, GPS and turn count | `NOISE_SIGMAS` |
| $p_{\text{drop}}$, $D$ | GPS-dropout start probability; burst length in steps | `gps_dropout_prob`, `dropout_duration` |
| $E$, $c$ | cost of one emission evaluation; cost of other constant work | (analysis only) |

---

## 1. Problem description

### 1.1 Motivation

GPS (GNSS) is unreliable inside parking structures, but a phone's barometer can sense small changes in altitude. A single barometer reading is noisy, though: the pressure difference between adjacent garage levels (about 0.36 hPa) is comparable to sensor noise. The algorithmic question is whether reasoning over the whole sequence of readings, using the fact that a car can only move one level at a time, is worth its extra computation compared with deciding each time step independently.

### 1.2 Research question

Following our instructor's framing, we put the comparison at the centre and ask three things:

1. **Information:** what does the sequence-aware decoder use that the per-step baseline does not?
2. **Cost:** what additional computation and memory does that require?
3. **Benefit:** under which conditions does the additional cost produce a meaningful improvement?

### 1.3 Inputs and outputs

- **Input:** an observation sequence $o_1, \dots, o_T$ with $o_t = (P_t, G_t, C_t, d_t)$, and an HMM $\lambda = (\pi, A, b)$ with $\pi_j = P(q_1 = j)$, $A_{ij} = P(q_t = j \mid q_{t-1} = i)$ and $b_j(o) = p(o_t = o \mid q_t = j)$.
- **Output of Viterbi:** a MAP floor sequence $\hat q = \arg\max_{q \in S^T} P(q \mid o_{1:T})$, or NO-FEASIBLE-PATH when $P(q, o_{1:T}) = 0$ for every $q$ (Section 5.2).

### 1.4 What "the best floor" means: three different objectives

"The most likely floor at every time step" is ambiguous, and the four decoders resolve it differently. We keep the three objectives separate throughout the report:

**Table 2.** The objective each decoder optimizes.

| Decoder | Returns | Optimizes | Uses $\pi, A$? | Output always physically valid? |
|-----------|---------------------------|----------------------|----------|------------------------------|
| Viterbi | a **MAP path** $\arg\max_q P(q \mid o_{1:T})$ | probability of the *whole* sequence | yes | yes, whenever a feasible path exists |
| Posterior | $\hat q_t = \arg\max_j P(q_t = j \mid o_{1:T})$ for each $t$ | expected number of correct steps | yes | no |
| Naive snap | $\hat q_t = \arg\max_j b_j(o_t)$ for each $t$ | per-step likelihood of one reading | no | no |
| Greedy | the best *legal* next floor after $\hat q_{t-1}$, one step at a time | no global objective (online heuristic) | yes | yes |

The posterior and naive answers are both "best per-step predictions", but of different quantities. Neither is a MAP path in general, and a sequence of per-step best floors can have probability 0 (Section 5.4, Table 7).

### 1.5 Preconditions and assumptions

- **P0 (nonempty input).** $T \ge 1$ and $F \ge 1$. For completeness, the implementation returns the empty sequence when $T = 0$ (the unique element of $S^0$), without creating or reading any table.
- **P1.** $\pi$ is a probability vector and every row of $A$ is a probability vector.
- **P2.** The emission function returns a non-negative value (equivalently, a log-value in $[-\infty, \infty)$) and terminates for every $(j, o)$.
- **P3 (Markov / conditional independence).** $q_t$ depends only on $q_{t-1}$, and $o_t$ depends only on $q_t$. This makes the path probability factor into per-step terms.
- **P4 (banded transitions; needed only for the $\Theta(TF)$ per-trip bound).** $A_{ij} = 0$ whenever $|i - j| > 1$. The code checks this when the model is built (`HMM.is_banded`) and falls back to scanning all $F$ predecessors when it fails, so P4 affects running time, not correctness.

**Impossible cases are allowed and defined.** We do *not* assume that every floor can be reached or that every reading is possible. We use $\log 0 = -\infty$, with $-\infty + x = -\infty$. A floor whose predecessors all have score $-\infty$ (including a floor with $N(j) = \varnothing$) gets $\delta_t(j) = -\infty$ and back-pointer NIL. If every complete path has probability 0, Viterbi returns NO-FEASIBLE-PATH instead of a floor sequence (Section 5.2).

For the comparison to be fair, the decoder in the main sweep knows the simulator's true $\pi$, $A$ and noise levels. Section 7.6 relaxes this on purpose, and Section 7.7 adds a sensor drift the decoder does not know about.

---

## 2. Simulation design

Simulated data lets us vary one factor at a time, which is what an algorithmic comparison needs. Parameter magnitudes are stylized, not calibrated to a particular garage; full details are in `docs/SIMULATION.md` and `sim_config.py`.

**Floor process.** Trips start on floor 1 with probability 0.9 and on floor 2 otherwise. Transitions are banded: interior floors stay with probability 0.7, go up with 0.2 and go down with 0.1; the two end floors stay with 0.8 and otherwise move to their single neighbour.

**Sensors.** Each reading is drawn from a truncated normal distribution around a floor-specific mean (Table 3).

**Table 3.** Sensor channels.

| Channel | Mean on floor $j$ | Truncation and notes |
|--------------------|-----------------------------------|---------------------------------------------|
| Pressure $P_t$ | $1013.25 - 0.36(j-1)$ hPa | $[950, 1050]$ hPa; $\approx$ 0.12 hPa/m lapse rate × 3 m per floor |
| GPS strength $G_t$ | 0.85 on the roof (floor $F$), 0.10 indoors | $[0, 1]$; set to 0 during a dropout |
| Turn count $C_t$ | 0.3 on the roof, 0.8 indoors | $[0, 10]$ |

The noise tiers set $(\sigma_P, \sigma_G, \sigma_C)$ to (0.05, 0.05, 0.08) for low, (0.20, 0.15, 0.25) for medium and (0.50, 0.30, 0.50) for high. Only pressure distinguishes indoor floors from one another; GPS and turn count only separate the roof from the covered levels.

**GPS dropout.** With $D = 1$, each step loses GPS independently with probability $p_{\text{drop}}$. With $D > 1$, a burst of exactly $D$ steps starts with probability $p_{\text{drop}}$ whenever the previous burst has ended and been followed by at least one step with GPS. During a dropout the decoder treats the GPS likelihood as 1 (uninformative).

**Main sweep.** $F \in \{3, 5, 8\}$; $T \in \{20, 50, 100\}$; $p_{\text{drop}} \in \{0, 0.3, 0.6\}$; $D \in \{1, 3, 5\}$, varied only when $p_{\text{drop}} > 0$; noise tier low, medium or high. That gives $3 \times 3 \times (3 + 2 \times 3 \times 3) = 189$ distinct cells, each run for 100 trials seeded deterministically from master seed 42. All four decoders run on the same trips.

---

## 3. Algorithm design

All four decoders share the same model $\lambda$; they differ only in how much of it, and of the observation sequence, they use (Table 4).

**Table 4.** What each decoder uses.

| | Naive | Greedy | Viterbi | Posterior |
|----------------|--------------|----------------------|----------------------|--------------------------|
| Current reading | yes | yes | yes | yes |
| $\pi$ and $A$ | | yes | yes | yes |
| Past readings | | only via its own past choices | yes | yes |
| Future readings | | | yes | yes |
| Objective | best floor for $o_t$ alone | locally best next floor | most probable **path** (MAP) | most probable floor **at each** $t$ |

### 3.1 Naive snap (baseline)

```
NAIVE(b, o[1..T])
  for t ← 1 to T:
    q[t] ← argmax over j in 1..F of log b[j](o[t])
  return q
```

### 3.2 Greedy constrained tracking

```
GREEDY(π, A, b, o[1..T])
  q[1] ← argmax over j of  log π[j] + log b[j](o[1])
  for t ← 2 to T:
    q[t] ← argmax over j with A[q[t−1]][j] > 0 of  log A[q[t−1]][j] + log b[j](o[t])
  return q
```

Greedy knows the transition model but commits to each floor immediately and never revises a choice. Comparing it with Viterbi separates the value of global optimization from the value of merely knowing $A$.

### 3.3 Viterbi decoding

Define the log-score of a partial path $q_{1:t}$, with $\log 0 = -\infty$:

$$
\mathrm{score}(q_{1:t}) = \log \pi_{q_1} + \log b_{q_1}(o_1) + \sum_{s=2}^{t} \bigl[\log A_{q_{s-1} q_s} + \log b_{q_s}(o_s)\bigr] = \log P(q_{1:t}, o_{1:t}) \qquad (1)
$$

Viterbi fills a table $\delta_t(j)$ of best scores and a table $\psi_t(j)$ of back-pointers:

```
VITERBI(π, A, b, o[1..T])                    ▷ precondition P0: T ≥ 1
  N ← BUILD-PREDECESSORS(A)                  ▷ Θ(F²) once per model; cached and reused
  for j ← 1 to F:                            ▷ initialization
    δ[1][j] ← log π[j] + log b[j](o[1]);   ψ[1][j] ← NIL
  for t ← 2 to T:                            ▷ recursion (outer loop: time)
    for j ← 1 to F:                          ▷ inner loop: floors
      best ← −∞;   ψ[t][j] ← NIL
      for each i in N(j):                    ▷ only legal predecessors
        s ← δ[t−1][i] + log A[i][j]
        if s > best:  best ← s;   ψ[t][j] ← i   ▷ strict >, so −∞ never sets a pointer
      δ[t][j] ← best + log b[j](o[t])        ▷ −∞ if ψ[t][j] = NIL or b = 0
  if max over j of δ[T][j] = −∞:             ▷ every complete path has probability 0
    return NO-FEASIBLE-PATH                  ▷ no back-pointer is read
  q[T] ← argmax over j of δ[T][j]            ▷ termination (first maximizer on ties)
  for t ← T−1 down to 1:                     ▷ backtracking; never reads NIL (Lemma 2)
    q[t] ← ψ[t+1][q[t+1]]
  return q
```

**Helper.** `BUILD-PREDECESSORS(A)` reads $A$ once to decide whether it is banded (every nonzero entry has $|i - j| \le 1$). If it is, $N(j)$ keeps only those $i \in \{j-1, j, j+1\}$ with $A_{ij} > 0$; otherwise $N(j)$ keeps every $i$ with $A_{ij} > 0$. A floor that cannot be entered at all has $N(j) = \varnothing$, so the inner loop never runs and $\psi_t(j)$ stays NIL.

Working in log space turns products of many small probabilities into sums, which avoids floating-point underflow on long trips. The emission densities are computed in log space too (`truncated_normal_logpdf`), for the reason given in Section 10.2.

### 3.4 Posterior (forward-backward) decoding

```
POSTERIOR(π, A, b, o[1..T])
  α̂[1][j] ← π[j]·b[j](o[1]);   c[1] ← Σ_j α̂[1][j];   α̂[1] ← α̂[1] / c[1]
  for t ← 2 to T:
    α̂[t][j] ← b[j](o[t]) · Σ_{i in N(j)} α̂[t−1][i]·A[i][j]
    c[t] ← Σ_j α̂[t][j];   α̂[t] ← α̂[t] / c[t]
  β̂[T][i] ← 1
  for t ← T−1 down to 1:
    β̂[t][i] ← Σ_{j : A[i][j] > 0} A[i][j]·b[j](o[t+1])·β̂[t+1][j] / c[t+1]
  for t ← 1 to T:
    γ[t][j] ← α̂[t][j]·β̂[t][j] / Σ_k α̂[t][k]·β̂[t][k];   q[t] ← argmax_j γ[t][j]
  return q
```

The per-step scale factors $c_t$ keep every value in $[0, 1]$, so even a 2,000-step trip does not underflow (this is tested). Each step's emissions are divided by their largest value before use, which leaves $\gamma$ unchanged and keeps very small densities representable.

### 3.5 Hand-worked example

We use a discrete 3-floor model with $\pi = (0.6, 0.3, 0.1)$, a banded $A$ with rows $(0.8, 0.2, 0)$, $(0.1, 0.7, 0.2)$ and $(0, 0.3, 0.7)$, and three observation symbols with the emission probabilities in Table 5. The observations are Low, High, Mid.

**Table 5.** Emission probabilities $b_j(o)$ of the hand-worked example.

| | Low | Mid | High |
|---|---|---|---|
| Floor 1 | 0.7 | 0.2 | 0.1 |
| Floor 2 | 0.2 | 0.6 | 0.2 |
| Floor 3 | 0.1 | 0.3 | 0.6 |

**Table 6.** Trellis values $e^{\delta_t(j)}$ (path probabilities). Bold marks the decoded path; the bracket gives the back-pointer $\psi_t(j)$.

| | $t = 1$ (Low) | $t = 2$ (High) | $t = 3$ (Mid) |
|---|---|---|---|
| Floor 3 | 0.01 (NIL) | 0.0072 (from 2) | 0.001512 (from 3) |
| Floor 2 | 0.06 (NIL) | **0.0168** (from 1) | **0.007056** (from 2) |
| Floor 1 | **0.42** (NIL) | 0.0336 (from 1) | 0.005376 (from 1) |

For example, $e^{\delta_2(2)} = \max(0.42 \cdot 0.2,\ 0.06 \cdot 0.7,\ 0.01 \cdot 0.3) \cdot b_2(\text{High}) = 0.084 \cdot 0.2 = 0.0168$. Floor 3 cannot be entered from floor 1, so the candidate $0.42 \cdot A_{13}$ is never examined. Backtracking from the largest final value (floor 2) gives the Viterbi path $[1, 2, 2]$ with probability 0.007056. Naive snap returns $[1, 3, 2]$, an impossible jump from floor 1 to floor 3. Greedy returns $[1, 1, 1]$ with probability 0.005376, lower than Viterbi's, which shows greedy is not optimal. Every entry is asserted in `test_hand_worked.py`.

---

## 4. Implementation

- **Language and dependencies.** Python 3, standard library only (`math.erf`, `random`) for the simulator and the decoders; matplotlib is used only for plots.
- **Decoders** (`hmm_model.py`): `naive_snap`, `greedy_constrained`, `viterbi_decode` (banded or dense mode) and `posterior_decode`. The `HMM` class checks once whether $A$ is banded and caches the predecessor and successor sets; `with_log_emissions` reuses that structure for every trip, so the $\Theta(F^2)$ scan of $A$ is paid once per model.
- **Edge cases.** `viterbi_decode` returns an empty path for $T = 0$, stores `None` (NIL) as the back-pointer of a floor with no finite-scoring predecessor, and raises `NoFeasiblePathError` when every complete path has probability 0.
- **Memory option.** `viterbi_decode(..., keep_delta=False)` keeps only two rows of $\delta$; it returns the same path and back-pointers (tested).
- **Log-space emissions.** The simulator's emission model returns $\log b_j(o)$ computed directly as a sum of truncated-normal log-densities, so a reading far from every floor mean stays finite instead of underflowing to 0 (Section 10.2).
- **Operation counters.** Each decoder accepts an optional `stats` dictionary that counts emission evaluations and transition checks, so the complexity claims are tested exactly rather than only timed.
- **Shared emissions.** `with_precomputed_emissions` evaluates every $\log b_j(o_t)$ once into a table. It lets several decoders share one emission pass, and lets the benchmark time the dynamic program separately from emission evaluation.
- **Simulator and metrics** (`simulation.py`, `gps_dropout.py`, `sim_config.py`): truncated-normal sampling by rejection, burst dropout masks, time-step accuracy, exact-sequence match and physical validity.
- **Experiments** (`experimental_sweep.py`, `extra_experiments.py`, `runtime_benchmark.py`) write CSV files to `results/`; `plot_results.py` and `results_markdown.py` turn them into figures and `docs/RESULTS.md`.
- **Tests** (`run_submission_check.py`): 38 unit, integration, brute-force and edge-case tests plus the hand-worked check. All pass on the submitted code.
- **Reproducibility.** Every run is seeded; re-running the pipeline reproduces every CSV exactly (commands in Appendix A).

---

## 5. Correctness reasoning

### 5.1 Termination

**Claim.** Under P2, each decoder halts on every input after a number of steps bounded by a function of $T$ and $F$ alone.

**Proof.** Every loop in the four decoders is a `for` loop over a range fixed before the loop starts: $1..F$, $2..T$, $T-1$ down to $1$, or a predecessor or successor set of size at most $F$ (possibly empty). No loop body changes its loop's bounds or index, and the decoders contain no recursion and no `while` loops. Each loop body does a constant number of arithmetic operations and comparisons plus calls to $b_j(\cdot)$, which terminate by P2. When $T = 0$ no loop runs. Viterbi's final check either returns NO-FEASIBLE-PATH immediately or runs exactly $T - 1$ backtracking iterations, each of which reads a back-pointer that Lemma 2 shows is set. $\blacksquare$

Because the number of iterations does not depend on the observation values, the best, worst and average cases are identical for all four decoders (Section 6.5).

### 5.2 Correctness of Viterbi

**Claim.** Under P0–P3, for every input:

- **(a)** if some floor sequence has positive probability, `VITERBI` returns a path $\hat q$ with $\mathrm{score}(\hat q) = \max_{q \in S^T} \mathrm{score}(q)$. Since $\log$ is increasing and $P(q \mid o) = P(q, o)/P(o)$ with $P(o) > 0$ fixed, $\hat q$ is a MAP floor sequence;
- **(b)** if every floor sequence has probability 0, `VITERBI` returns NO-FEASIBLE-PATH. This is the correct answer: $P(o) = 0$, so $P(q \mid o)$ is undefined and no MAP path exists.

In both cases no NIL back-pointer is ever followed.

**Lemma 1 (invariant).** For every $t \in \{1, \dots, T\}$ and $j \in S$, $\delta_t(j)$ is the best log-score of any partial path that ends on floor $j$ at time $t$, where the best score of a set of paths that all have probability 0 is $-\infty$:

$$
\delta_t(j) = \max_{q_{1:t} \,:\, q_t = j} \mathrm{score}(q_{1:t}) \qquad (2)
$$

*Base case ($t = 1$).* The only path of length 1 ending at $j$ is $(j)$, whose score is $\log \pi_j + \log b_j(o_1) = \delta_1(j)$, which may be $-\infty$.

*Inductive step.* Assume the invariant at $t - 1$. Every path $q_{1:t}$ with $q_t = j$ is a prefix $q_{1:t-1}$ ending at some floor $i$, followed by $j$. By P3 its score splits as

$$
\mathrm{score}(q_{1:t}) = \mathrm{score}(q_{1:t-1}) + \log A_{ij} + \log b_j(o_t) \qquad (3)
$$

The last two terms depend only on $i$ and $j$, so maximizing over all paths ending at $j$ is the same as first maximizing over prefixes ending at each $i$ and then over $i$ (optimal substructure). By the inductive hypothesis,

$$
\max_{q_{1:t} \,:\, q_t = j} \mathrm{score}(q_{1:t}) = \max_{i \in S} \bigl[\delta_{t-1}(i) + \log A_{ij}\bigr] + \log b_j(o_t) \qquad (4)
$$

Restricting the maximum to $N(j)$ changes nothing, because for $i \notin N(j)$ the term contains $\log A_{ij} = -\infty$. The code computes exactly this maximum. If $N(j) = \varnothing$ or every term is $-\infty$, the maximum is $-\infty$; the code leaves $best = -\infty$, so $\delta_t(j) = -\infty$, matching (4). Hence the invariant holds at $t$. $\blacksquare$

**Lemma 2 (NIL safety).** For $t \ge 2$: if $\delta_t(j) > -\infty$, then $\psi_t(j) \ne \text{NIL}$ and $\delta_{t-1}(\psi_t(j)) > -\infty$.

*Proof.* $\delta_t(j) = best + \log b_j(o_t)$ is finite only if $best$ is finite. $best$ starts at $-\infty$ and changes only through the strict test `s > best`, which also sets $\psi_t(j)$. So a finite $best$ means the pointer was set, to an $i^*$ with $\delta_{t-1}(i^*) + \log A_{i^* j} = best$. Both terms on the left are then finite. $\blacksquare$

**Proof of the claim.** By Lemma 1 at $t = T$, $\max_j \delta_T(j) = \max_q \mathrm{score}(q)$.

- **Case (b).** If this maximum is $-\infty$, every path has probability 0, and the code returns NO-FEASIBLE-PATH before reading any $\psi$.
- **Case (a).** Otherwise the code picks $\hat q_T$ with a finite $\delta_T(\hat q_T)$. By Lemma 2 and backward induction on $t$, each read $\psi_{t+1}(\hat q_{t+1})$ is set, and each $\delta_t(\hat q_t)$ is finite. Because $\psi_{t+1}(\hat q_{t+1})$ attains the maximum in the recurrence for $\delta_{t+1}(\hat q_{t+1})$,

$$
\delta_{t+1}(\hat q_{t+1}) = \delta_t(\hat q_t) + \log A_{\hat q_t \hat q_{t+1}} + \log b_{\hat q_{t+1}}(o_{t+1}) \qquad (5)
$$

Summing (5) for $t = 1, \dots, T - 1$ telescopes to $\mathrm{score}(\hat q) = \delta_T(\hat q_T)$, which is the maximum. $\blacksquare$

**Remarks.**

- **Ties:** any maximizer is a valid MAP path; the code keeps the first one it finds.
- **Physical validity:** in case (a), every term of $\mathrm{score}(\hat q)$ is finite, so every consecutive pair has $A_{\hat q_t \hat q_{t+1}} > 0$. With a banded $A$, Viterbi therefore never jumps more than one floor. This is guaranteed by construction, not observed empirically.
- **Partially impossible trellises are fine:** individual cells may be $-\infty$ with NIL pointers (Table 6 has none, but `test_edge_cases.py` builds a model where floor 3 can never be entered). The path is still exact as long as one complete path is feasible.

**Implementation evidence.** `test_correctness.py` compares Viterbi with exhaustive enumeration of all $F^T$ paths on 200 random banded HMMs and 200 random dense HMMs ($2 \le F \le 4$, $1 \le T \le 6$), plus 400 more in dense mode, with no mismatches. `test_edge_cases.py` adds 300 random *sparse* models, with zero entries in $\pi$, $A$ and the emission table. In every one, Viterbi either matched the brute-force optimum or, exactly when brute force found every path impossible, raised `NoFeasiblePathError`; both outcomes occur in the test. Further tests cover the empty input, an unreachable floor (NIL pointers), and two hand-built infeasible inputs. These tests also caught a real bug in our first version: the code always restricted the maximum to $\{j-1, j, j+1\}$, even when $A$ was not banded, and returned a suboptimal path in 183 of 300 dense cases. The fix restricts the scan only when $A$ is verified to be banded, which is exactly when the proof allows it.

### 5.3 Correctness of the other decoders

- **Naive snap** returns, for each $t$ separately, a floor maximizing $b_j(o_t)$: the per-step maximum-*likelihood* estimate, correct by the definition of argmax. It ignores $\pi$ and $A$, so it is not even the per-step maximum-*posterior* floor, and nothing ties consecutive steps together.
- **Greedy** always returns a physically valid path, because it only chooses $j$ with $A_{q_{t-1} j} > 0$. It makes no optimality claim: the hand-worked example is a counterexample, and a test checks that its score never exceeds Viterbi's.
- **Posterior decoding.**
  - *Recurrences.* Let $\alpha_t(j) = P(o_{1:t}, q_t = j)$ and $\beta_t(i) = P(o_{t+1:T} \mid q_t = i)$.
  - *Scaling.* By induction, the scaled values satisfy $\hat\alpha_t(j) = \alpha_t(j)/P(o_{1:t})$ and $\hat\beta_t(i) = \beta_t(i)/P(o_{t+1:T} \mid o_{1:t})$. So $\hat\alpha_t(j)\hat\beta_t(j)$ is proportional to $\alpha_t(j)\beta_t(j) = P(q_t = j, o_{1:T})$, by a factor independent of $j$. Normalizing over $j$ gives the exact posterior $\gamma_t(j) = P(q_t = j \mid o_{1:T})$, which is checked against brute force.
  - *Objective.* The expected number of correct steps is $E[\sum_t \mathbf{1}(\hat q_t = q_t) \mid o] = \sum_t \gamma_t(\hat q_t)$, and each term is maximized independently by $\hat q_t = \arg\max_j \gamma_t(j)$. Posterior decoding is therefore optimal for expected time-step accuracy, not for the probability of the path.

### 5.4 A MAP path is not a sequence of best per-step predictions

The two objectives in Section 5.3 really do disagree. The hand-worked model with readings High, Low, High gives three different answers (Table 7, asserted in `test_edge_cases.py`):

**Table 7.** One input, three objectives (hand-worked model, readings High, Low, High).

| Decoder | Answer | What it maximizes | $P(\text{answer} \mid o)$ |
|--------------------------|------------|------------------------------------|--------------------------|
| Viterbi (MAP path) | $[1, 1, 1]$ | probability of the whole path | **0.244** (the maximum) |
| Posterior (best floor per step) | $[1, 1, 3]$ | $\gamma_t(j)$ at each $t$: 0.425, 0.412, 0.363 | **0** (uses $A_{13} = 0$) |
| Naive (best reading per step) | $[3, 1, 3]$ | $b_j(o_t)$ at each $t$ | **0** |

At $t = 3$ floor 3 is the single most probable floor ($\gamma_3 = 0.363$ vs 0.350 for floor 2 and 0.288 for floor 1), and at $t = 2$ floor 1 is. But no trip can be on floor 1 and then on floor 3 one step later. The per-step answers maximize a sum of per-step scores, and nothing in that objective forbids an impossible pair. The MAP path is the best single trip. This is why posterior decoding scores slightly higher on per-step accuracy (Section 7.2) yet can produce physically impossible paths.

---

## 6. Complexity analysis

Let $E$ be the cost of one emission evaluation $b_j(o_t)$. In our simulator this is three truncated-normal log-densities: a few `erf` and `log` calls, a cost independent of $T$ and $F$. Let $c$ be the cost of other constant work: an addition, a comparison, a logarithm, or a table read or write.

### 6.1 Size of the predecessor sets

For a banded $A$ whose band entries are all positive, floor 1 has predecessors $\{1, 2\}$, floor $F$ has $\{F-1, F\}$, and each of the $F - 2$ interior floors has three:

$$
\sum_{j=1}^{F} |N(j)| = 2 + 2 + 3(F - 2) = 3F - 2 \qquad (6)
$$

The same count applies to successor sets. For a dense $A$ the sum is $F^2$. Both counts are asserted in `test_edge_cases.py` for $F \in \{3, 8, 20\}$.

### 6.2 Viterbi

**Table 8.** Viterbi time by phase.

| Phase | Emission evaluations | Transition checks | Other work |
|------------------------------|------------------|--------------------------|--------------------------|
| Build $N(\cdot)$: read $A$, check banded | – | – | $\Theta(F^2)$, once per model |
| Initialization | $F$ | – | $\Theta(F)$ |
| Recursion, $t = 2, \dots, T$ | $(T-1)F$ | $(T-1)\sum_j \lvert N(j)\rvert$ | $\Theta(TF)$ table writes |
| Termination and feasibility check | – | – | $\Theta(F)$ |
| Backtracking | – | – | $\Theta(T)$ |

Adding the rows, with $R(T, F)$ denoting running time:

$$
R_{\text{banded}}(T, F) = \underbrace{\Theta(F^2)}_{\text{setup}} + TF \cdot E + (T-1)(3F-2)\cdot c + \Theta(TF) = \Theta(F^2 + TF) \qquad (7)
$$

$$
R_{\text{dense}}(T, F) = \Theta(F^2) + TF \cdot E + (T-1)F^2 \cdot c + \Theta(TF) = \Theta(TF^2) \qquad (8)
$$

**The headline comparison keeps the setup term.** Naive snap needs no setup: $R_{\text{naive}}(T, F) = TF \cdot E + \Theta(TF) = \Theta(TF)$. Banded Viterbi is $\Theta(F^2 + TF)$, which is the same order as naive in either of two situations:

1. **$A$ has already been processed.** Our `HMM` object builds and caches $N(\cdot)$ once, and every trip decoded with that model reuses it. Over $m$ trips, Viterbi then costs $\Theta(F^2 + mTF)$ in total, or $\Theta(F^2/m + TF)$ per trip.
2. **$T \ge F$**, so that $F^2 \le TF$. This holds in every main-sweep cell ($T \ge 20$, $F \le 8$) and every targeted experiment ($T = 100$, $F = 5$).

When neither holds, for a single short trip in a tall garage, the $\Theta(F^2)$ setup dominates, and banded Viterbi is asymptotically more expensive than naive snap. `test_correctness.py` asserts the exact per-trip counts: $TF$ emission evaluations, and $(T-1)(3F-2)$ banded versus $(T-1)F^2$ dense transition checks, for $F \in \{3, 8, 20\}$.

**Space.** Counting auxiliary memory (not the input $A$, $\pi$ and $o$):

**Table 9.** Viterbi auxiliary space.

| Structure | Banded $A$ | Dense $A$ |
|----------------------------------------|------------------------------|------------------------------|
| $\delta$ table | $T \times F$ | $T \times F$ |
| $\psi$ table | $T \times F$ | $T \times F$ |
| Predecessor lists $N(\cdot)$ | $3F - 2$ entries | $F^2$ entries |
| Output path | $T$ | $T$ |
| **Total** | $\Theta(TF)$ | $\Theta(TF + F^2)$ |

The dense predecessor lists are real storage: `get_predecessors` caches a list of up to $F$ floors for each of the $F$ floors. With `keep_delta=False`, only two rows of $\delta$ are kept, which cuts that table from $\Theta(TF)$ to $\Theta(F)$. The total is unchanged, though, because $\psi$ must be kept in full for backtracking unless parts are recomputed (checkpointing), which trades time for memory.

### 6.3 Naive, greedy and posterior

- **Naive:** $TF$ emission evaluations and comparisons, and no setup; time $\Theta(TF)$, space $\Theta(T)$ for the output.
- **Greedy:** $F$ evaluations at $t = 1$, then at most 3 per step for a banded $A$, after the same $\Theta(F^2)$ setup; time $\Theta(F^2 + T)$, which is $\Theta(T + F)$ once $A$ is processed; space $\Theta(T)$ plus the successor lists. It is the only decoder that does not evaluate every $b_j(o_t)$.
- **Posterior:** the same setup, $TF$ emission evaluations, $(T-1)(3F-2)$ multiply-adds in each of the forward and backward passes, and $\Theta(TF)$ normalization. Time is $\Theta(F^2 + TF)$ banded or $\Theta(TF^2)$ dense. Space is $\Theta(TF)$ for $\hat\alpha$, $\hat\beta$ and the emission table, plus $\Theta(F)$ (banded) or $\Theta(F^2)$ (dense) for the predecessor and successor lists.

### 6.4 What the extra information costs

Once $A$ has been processed, naive snap and banded Viterbi both evaluate exactly $TF$ emissions per trip and have the same asymptotic order. Viterbi's extra work changes only the constant factor and the memory ($\Theta(TF)$ versus $\Theta(T)$): the $(T-1)(3F-2)$ transition checks and the $\delta$/$\psi$ bookkeeping. The setup adds a one-time $\Theta(F^2)$. This gives three testable predictions for repeated decoding with one model:

1. **Decoder work alone:** Viterbi's time divided by naive's should level off as $F$ grows, not keep rising.
2. **End to end:** that ratio should approach $(E + c_{\text{Vit}}) / (E + c_{\text{naive}})$, which is close to 1 when the emission cost $E$ dominates.
3. **Banded vs dense:** the banded structure saves a factor of $F^2/(3F-2) \approx F/3$ in transition checks, so the dense/banded time ratio should grow roughly linearly in $F$.

### 6.5 Best, worst and average case

No loop bound depends on the observation values or on which branch of a comparison is taken. Viterbi's feasibility check comes after the loops, so even an infeasible input does the full forward pass. Every input of size $(T, F)$ therefore costs the same number of operations, and the best, worst and average cases coincide for all four decoders.

### 6.6 Measured cost vs. theory

`runtime_benchmark.py` times each decoder at $T \in \{50, 100, 200, 400\}$ and $F \in \{3, 8, 16, 32, 64\}$ (medium noise). Each timing is the best of three batches, each run for at least 50 ms. The model is built before timing starts, so the one-time $\Theta(F^2)$ setup is excluded: this is the "already processed" case of Section 6.2. The benchmark times two modes: emissions evaluated inside the decoder (end to end), and emissions precomputed, which isolates the decoder's own work. Table 10 shows $T = 400$.

**Table 10.** Operation counts and measured time ratios at $T = 400$.

| $F$ | Transition checks, banded | Transition checks, dense | Decoder-only: Viterbi / naive | Decoder-only: dense / banded | End to end: Viterbi / naive |
|------|------------------|------------------|-------------------|-------------------|--------------------|
| 3 | 2,793 | 3,591 | 6.1× | 1.1× | 1.32× |
| 8 | 8,778 | 25,536 | 8.0× | 2.0× | 1.35× |
| 16 | 18,354 | 102,144 | 9.1× | 3.4× | 1.36× |
| 32 | 37,506 | 408,576 | 9.8× | 6.1× | 1.38× |
| 64 | 75,810 | 1,634,304 | 10.4× | 11.7× | 1.37× |

![Decoder-only time vs F](../figures/runtime_dp_only.png)

*Figure 1. Decoder-only time per trip vs. number of floors $F$ at $T = 400$ (emissions precomputed, log-log axes). Naive and banded Viterbi run parallel (same order); dense Viterbi pulls away.*

![End-to-end time vs F](../figures/runtime_end_to_end.png)

*Figure 2. End-to-end time per trip, including emission evaluation. Emission cost dominates, so naive and Viterbi stay within 1.4× of each other.*

The timings were measured on one of our laptops with the Milestone 5 code. The final code computes emissions in log space (Section 10.2), which changes no operation count: the tests assert the same $TF$ emission evaluations and transition checks. We did not re-time after that change, so the wall-clock ratios are supporting evidence only. The asymptotic claims rest on the derivation and the exact counts.

---

## 7. Experiments and results

### 7.1 Methodology

- **Trials and pairing.** Each main-sweep cell runs 100 trials. Each trial generates a fresh true path and observation sequence, then all four decoders decode the same data (a paired comparison).
- **Metrics.** Time-step accuracy (fraction of $t$ with $\hat q_t = q_t$); full-path validity (no consecutive pair differs by more than one floor); illegal jumps per 100 steps; effective dropout fraction (share of steps actually without GPS).
- **Uncertainty.** 95% confidence intervals over trials. For an average over $k$ independent cells we use $\pm 1.96\sqrt{\sum_i s_i^2/n_i}\,/\,k$, where $s_i$ is cell $i$'s sample standard deviation and $n_i$ its number of trials.
- **Targeted experiments** (`extra_experiments.py`) use $F = 5$, $T = 100$ and 200 paired trials per condition, with $p_{\text{drop}} = 0.3$ and $D = 3$ unless the experiment varies them.

### 7.2 Information: what does sequence decoding buy?

**Table 11.** Time-step accuracy by noise tier, averaged over the 63 cells of each tier (± 95% CI).

| Noise tier | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |
|--------------|------------------|------------------|------------------|------------------|--------------|
| low | 100.0% | 100.0% | 100.0% | 100.0% | +0.0 pp |
| medium | 88.9% ± 0.2 | 89.3% ± 0.2 | 82.0% ± 0.2 | 77.3% ± 0.2 | +11.7 pp |
| high | 68.3% ± 0.3 | 70.5% ± 0.3 | 49.2% ± 0.4 | 50.2% ± 0.3 | +18.1 pp |

![Accuracy by noise tier](../figures/accuracy_vs_noise.png)

*Figure 3. Time-step accuracy by noise tier, averaged over all main-sweep cells (95% confidence intervals).*

![Accuracy vs noise ratio](../figures/noise_ratio_accuracy.png)

*Figure 4. Time-step accuracy as pressure noise grows relative to one floor of pressure, $\sigma_P / 0.36$ hPa ($F = 5$, $T = 100$, 200 paired trials, 95% CI). GPS and turn-count noise are scaled by the same factor.*

The low tier is too easy to separate the decoders, so we also swept noise continuously (Figure 4). Five findings:

- **Where the gap opens.** Near a ratio of 0.3. At a ratio of 1.0, where the noise equals one floor of pressure, Viterbi reaches 77.1% and naive 58.1%.
- **Greedy matches naive at high noise** (49.2% vs 50.2%) even though it has the same model as Viterbi. Most of Viterbi's gain therefore comes from optimizing over the whole sequence, not from merely knowing $A$.
- **Posterior beats Viterbi per step** by 0.4 pp (medium) to 2.2 pp (high), exactly as Sections 5.3 and 5.4 predict: it maximizes per-step accuracy, Viterbi maximizes path probability.
- **Garage height.** At high noise the gain is +13.7 pp for $F = 3$ (74.4% vs 60.7%), +18.8 pp for $F = 5$ (67.4% vs 48.6%) and +21.8 pp for $F = 8$ (63.2% vs 41.4%). More floors give a noisy reading more wrong levels to point at.
- **Trip length barely matters.** Averaged over the medium and high cells, the gain is 15.1, 15.2 and 14.4 pp for $T = 20$, 50 and 100. Viterbi's advantage at a step comes from nearby readings in the same floor visit, not from the total trip length (Figure 5).

![Gain vs trip length](../figures/accuracy_gain_vs_trip_length.png)

*Figure 5. Viterbi − naive accuracy gain by trip length at medium noise. The gain does not grow with $T$.*

**Physical validity.** Viterbi and greedy are valid in every trial, by construction (Section 5.2). Naive is not (Table 12). Posterior decoding can produce an illegal jump (Table 7), but 99.8% of its high-noise paths were valid.

**Table 12.** Physical validity of naive snap.

| Noise tier | Naive paths fully valid | Naive illegal jumps per 100 steps |
|---|---|---|
| low | 99.7% | 0.007 |
| medium | 14.7% | 6.8 |
| high | 0.9% | 27.1 |

![Illegal jumps by noise tier](../figures/validity_vs_noise.png)

*Figure 6. Illegal floor jumps (more than one level in one step) per 100 steps, by noise tier. Viterbi and greedy are zero by construction.*

### 7.3 Cost

See Section 6.6. Once the model is built, sequence decoding costs about 1.35× naive's time end to end and $\Theta(TF)$ instead of $\Theta(T)$ memory, after a one-time $\Theta(F^2)$ setup. A dense transition model would cost $\Theta(TF^2)$ time (11.7× slower than banded at $F = 64$ in the decoder-only benchmark) and $\Theta(TF + F^2)$ space.

### 7.4 Benefit: floor dwell time

We set the true and the assumed stay probability $s$ equal on every floor and vary it; the expected time on a floor is $1/(1-s)$ steps. Interior floors split the remaining $1 - s$ as one third down and two thirds up, the same 1:2 shape as the default model.

**Table 13.** Viterbi − naive accuracy gain vs. expected dwell time.

| Expected dwell (steps) | 2 | 3.3 | 6.7 | 20 | 100 |
|---|---|---|---|---|---|
| Gain, medium noise (pp) | +9.4 | +11.4 | +17.8 | +24.0 | +24.8 |
| Gain, high noise (pp) | +15.0 | +19.1 | +26.0 | +39.1 | +42.8 |

![Gain vs dwell time](../figures/dwell_gain.png)

*Figure 7. Viterbi − naive accuracy gain vs. expected time spent on a floor (95% CI).*

Naive ignores $A$, so its accuracy barely changes. Viterbi effectively pools all readings from a floor visit, so longer visits give it more evidence. Our default simulator changes floor every 3–5 steps, near the least favourable end of this range.

### 7.5 Benefit: GPS dropout

**Table 14.** Main-sweep cells with $p_{\text{drop}} > 0$, by burst length $D$.

| | $D = 1$ (independent) | $D = 3$ | $D = 5$ |
|---|---|---|---|
| Steps without GPS | 45.0% | 56.0% | 67.6% |
| Viterbi accuracy | 86.0% | 85.5% | 85.1% |
| Naive accuracy | 76.1% | 75.6% | 74.9% |

Dropout moves the averages very little, and the targeted experiment explains why:

- **Mostly a roof effect.** GPS only separates the roof from covered levels. At medium noise, losing GPS entirely lowers Viterbi's roof accuracy from 99.9% to 93.8%, but its indoor accuracy only from 87.6% to 85.9%.
- **Coverage, not burst shape.** Bursts of 5 at $p_{\text{drop}} = 0.3$ (59.3% of steps without GPS) give Viterbi 89.3%; independent dropout at $p_{\text{drop}} = 0.6$ (59.8% without GPS) gives 89.4%. The decoder treats each dropout step as an uninformative GPS reading, so how outages are grouped has no separate effect.

![Roof vs indoor accuracy under dropout](../figures/dropout_roof_vs_indoor.png)

*Figure 8. Accuracy on roof vs. indoor time steps as the fraction of steps without GPS grows. Dropout mainly costs roof accuracy.*

### 7.6 Model mismatch

In the main sweep the decoder knows the true model. Here we deliberately give it the wrong one (Table 15; the full table is in `docs/RESULTS.md`).

**Table 15.** Accuracy when the decoder's assumed model differs from the true one.

| True setting | Decoder assumes | Viterbi | Posterior | Greedy | Naive |
|------------------------|--------------------|--------------|--------------|--------------|--------------|
| noise: medium | medium (matched) | 89.8% | 90.2% | 83.7% | 78.9% |
| noise: medium | low | 84.6% | 84.6% | 81.1% | 78.7% |
| noise: medium | high | 80.4% | 83.3% | 37.9% | 78.0% |
| noise: high | high (matched) | 70.6% | 72.4% | 52.5% | 51.9% |
| noise: high | low | 59.0% | 59.0% | 55.3% | 50.4% |
| noise: low | medium | 96.9% | 97.5% | 87.4% | 100.0% |
| noise: low | high | 84.1% | 85.6% | 18.9% | 100.0% |
| P(stay) 0.7, high noise | 0.7 (matched) | 67.3% | 69.3% | 50.6% | 47.4% |
| P(stay) 0.7, high noise | 0.33 | 56.1% | 63.4% | 53.8% | 47.4% |
| P(stay) 0.7, high noise | 0.98 | 57.2% | 59.8% | 7.9% | 47.4% |

![Accuracy under transition mismatch](../figures/model_mismatch_transition.png)

*Figure 9. Accuracy when the decoder assumes the wrong P(stay); the true value is 0.7 (dashed line). 95% CI.*

- **Viterbi degrades but still wins** whenever the true noise is medium or high, under every mismatch we tried.
- **The failure case** is precise sensors with a decoder that assumes noisy ones (96.9% and 84.1% vs naive's 100%). The decoder then trusts $A$ over clear evidence.
- **Greedy is fragile.** An over-sticky $A$ traps it on one floor, because it can never revise a choice.
- **Posterior decoding** is the most robust of the four.

The "true high, assumes low" row is the only number that changed after the Milestone 5 draft (58.7% → 59.0% for Viterbi): in 2 of its 200 trials the old linear-space emissions underflowed to 0 on every floor (Section 10.2).

### 7.7 Limitation test: uncorrected barometric drift

Real barometers drift with the weather, but our decoder assumes a fixed sea-level reference. To measure how much this matters, we add a drift to every pressure reading. The drift grows linearly from 0 at the first step to a total $\Delta$ at the last step, with its sign alternating by trial, and the decoder is not told about it. The same 200 trips are used at every drift level.

**Table 16.** Accuracy under uncorrected pressure drift ($F = 5$, $T = 100$, 200 paired trials).

| Noise | Drift at trip end (fl. = floors) | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |
|----------|----------------------|------------|------------|------------|------------|--------------------|
| medium | 0 | 89.6% | 89.9% | 83.4% | 78.0% | +11.6 pp |
| medium | 0.09 hPa (¼ fl.) | 87.9% | 88.3% | 82.5% | 77.3% | +10.7 pp |
| medium | 0.18 hPa (½ fl.) | 84.7% | 84.9% | 79.6% | 74.9% | +9.8 pp |
| medium | 0.36 hPa (1 fl.) | 74.4% | 74.5% | 71.0% | 68.0% | +6.4 pp |
| medium | 0.72 hPa (2 fl.) | 58.0% | 57.9% | 54.2% | 55.0% | +3.0 pp |
| high | 0 | 68.7% | 70.9% | 51.6% | 50.1% | +18.6 pp |
| high | 0.36 hPa (1 fl.) | 62.6% | 63.9% | 50.3% | 49.0% | +13.6 pp |
| high | 0.72 hPa (2 fl.) | 51.8% | 52.1% | 46.2% | 45.6% | +6.3 pp |

![Accuracy under pressure drift](../figures/pressure_drift.png)

*Figure 10. Accuracy as an uncorrected pressure drift grows (95% CI). Every decoder loses accuracy; Viterbi's advantage shrinks but does not reverse.*

- **Drift hurts every decoder.** By two floors of drift at medium noise, Viterbi's accuracy falls from 89.6% to 58.0%.
- **Viterbi's advantage shrinks.** At medium noise its gain over naive falls from +11.6 to +3.0 pp. A systematic offset misleads every reading in the same direction, so pooling readings no longer averages the error away.
- **Viterbi never falls below naive here,** but a drift of a fraction of a floor already costs several points.

Since real weather drift is several hPa per day, a deployed system would need a drift model or a reference barometer. Decoding pressure *differences* between steps would also work.

---

## 8. Integrated analysis: does the evidence support the theory?

Table 17 lists each theoretical prediction from Sections 5 and 6 and where it was tested.

**Table 17.** Theoretical predictions vs. observations.

| Prediction | From | Observed |
|--------------------------------------|--------------|------------------------------------------------|
| Viterbi returns a MAP path whenever one exists, else NO-FEASIBLE-PATH | §5.2 | Matches brute force on 800 random HMMs; on 300 sparse models it matches or raises exactly when brute force finds no feasible path |
| Backtracking never reads a NIL pointer | §5.2, Lemma 2 | Asserted in code and in the unreachable-floor test |
| Viterbi paths are always physically valid | §5.2 | Valid in every trial of every cell |
| MAP path ≠ best per-step predictions | §5.4 | Table 7; posterior +0.4 to +2.2 pp per step (§7.2) |
| Exact counts $TF$ and $(T-1)(3F-2)$ vs $(T-1)F^2$; stored predecessors $3F-2$ vs $F^2$ | §6.1–6.2 | Asserted by tests; counts match Table 10 |
| Two-row $\delta$ gives the same path | §6.2 | Identical paths and back-pointers on 200 random models and 5 long trips |
| Same order once $A$ is processed; decoder-only ratio levels off | §6.4 | 6.1× → 10.4× over a 21× increase in $F$, flattening (§6.6) |
| End-to-end ratio near 1 | §6.4 | 1.32–1.38× (§6.6) |
| Dense/banded ratio grows linearly in $F$ | §6.4 | Roughly doubles each time $F$ doubles (§6.6) |

**Reading the timing results.**

- **Viterbi vs naive.** The decoder-only ratio levels off at about 10× instead of growing with $F$, consistent with both being $\Theta(TF)$ per trip once the model is built. It is lower at small $F$ because the two end floors, which have only two predecessors each, make up a larger share of the floors there.
- **Dense vs banded.** This ratio grows linearly, but with a slope below $F/3$: 11.7× measured vs $F^2/(3F-2) \approx 21.6$ at $F = 64$. Every $(t, j)$ cell also has fixed work, an emission lookup and table writes, that is the same in both versions.

One expectation was not supported. Our proposal expected longer trips to favour Viterbi, but the gain is flat in $T$ (§7.2). The dwell-time experiment explains why: what matters is how long the car stays on each floor, not how long the trip is.

**Answers to the research question.**

1. **Information.** Viterbi adds the transition model and every other reading of the trip, combined by dynamic programming into one globally optimal path, a MAP path rather than a string of per-step best guesses. Greedy, which adds the transition model alone, gains little, so the global optimization is what matters.
2. **Cost.** $\Theta(F^2 + TF)$ time for banded Viterbi against $\Theta(TF)$ for naive snap. That is the same order once the transition matrix has been processed (as in our implementation, which builds the predecessor lists once per model) or when $T \ge F$, with about 1.35× the time end to end. Memory is $\Theta(TF)$ instead of $\Theta(T)$. Without the banded structure, time becomes $\Theta(TF^2)$ and the predecessor lists add $\Theta(F^2)$ space.
3. **Benefit.** The gain is meaningful when single readings are ambiguous (pressure noise of roughly a third of a floor or more), when floors persist for several steps, when the garage has more floors, and when the model is roughly right. It vanishes when sensors already separate floors, shrinks under barometric drift, and can turn negative when the decoder badly over-estimates noise.

---

## 9. Tradeoffs and limitations

### 9.1 Strengths and weaknesses of our approach

- **Strengths:**
  - provably optimal paths, with a defined answer even for infeasible inputs;
  - physically valid output by construction;
  - the same per-trip asymptotic time as the baseline once the model is built;
  - large gains exactly where per-step decisions are least reliable;
  - every number reproducible from seeded code.
- **Weaknesses:**
  - $\Theta(TF)$ memory instead of $\Theta(T)$, and a $\Theta(F^2)$ setup;
  - needs the whole trip before answering (offline);
  - relies on a reasonably correct, drift-free model;
  - slightly lower per-step accuracy than posterior decoding.

### 9.2 Alternatives

- **Naive snap** is adequate only with precise sensors. It is the cheapest in memory and needs no setup.
- **Greedy** is the cheapest decoder that respects the transition model, and the only one usable online without delay, but it is fragile under model mismatch.
- **Posterior decoding** is better when only per-step accuracy matters and an occasional impossible transition is acceptable. It was also the most robust to mismatch.
- **Brute force** is exact but $\Theta(F^T)$, so we use it only as a test oracle on tiny inputs.
- **Dense Viterbi** gives the same answers as banded Viterbi but costs $\Theta(TF^2)$ time and $\Theta(F^2)$ predecessor storage. It is needed only if cars could skip floors.

### 9.3 Limitations of the implementation and experiments

- Sensors are simulated with stylized parameters; we make no claims about real garages.
- Pressure is absolute with a known sea-level reference. Section 7.7 shows that uncorrected drift of a fraction of a floor already costs accuracy, and real weather drift is larger; no drift correction is implemented.
- GPS dropout is independent of the floor, although in reality an outage is itself evidence of being indoors. We kept this deliberately. Linking dropout to the floor would make dropout informative and change what Section 7.5 measures, and the current model isolates the effect of missing data.
- In the main sweep the decoder knows the true model. Learning $\pi$, $A$ and the noise levels from data (Baum-Welch) is not implemented.
- Time is discrete, and there is no map, IMU, or Wi-Fi/BLE fusion.
- Brute-force tests cover only $F \le 4$, $T \le 6$; correctness on larger inputs rests on the proof.
- The timing benchmark predates the log-space emission change (Section 6.6).

---

## 10. Revisions since the previous milestones

### 10.1 Response to instructor feedback

Each comment below is quoted from the instructor's feedback on Milestone 2 (Algorithm Design + Correctness), the November 8 Algorithm Design and Complexity checkpoint ("Checkpoint"), or the Milestone 5 draft.

**Table 18.** Instructor comments and how this report addresses them.

| Feedback | What we changed | Where |
|--------------------------------|------------------------------------------------|--------------------|
| "Specify that the observation sequence is nonempty." (Milestone 2) | Added precondition P0 ($T \ge 1$, $F \ge 1$) and defined $T = 0$ as the empty path; tested | §1.5, §3.3, §5.1 |
| "Define what happens when a floor has no legal predecessor." (Milestone 2) | Back-pointer NIL and $\delta_t(j) = -\infty$; Lemma 2 proves a finite score always has a set pointer; tested with an unreachable floor | §1.5, §3.3, §5.2 |
| "...or every complete path scores zero"; "define the result for ... an all-impossible final row so reconstruction never reads an unset backpointer." (Milestone 2, Checkpoint) | Viterbi returns NO-FEASIBLE-PATH before backtracking; proof case (b); `NoFeasiblePathError`; 300 sparse brute-force cases. Doing this exposed an underflow bug (§10.2) | §3.3, §5.2, §10.2 |
| "Include Θ(F²) auxiliary space for dense predecessor lists." (Checkpoint, Milestone 5) | Space table with $3F-2$ vs $F^2$ stored predecessors; dense total $\Theta(TF + F^2)$; stored counts tested | §6.2 (Table 9), §6.3 |
| "Retain the F² setup cost when comparing banded Viterbi with naive snap"; "keep the Θ(F²) setup term unless the matrix has already been processed or T is at least F." (Checkpoint, Milestone 5) | Headline is now $\Theta(F^2 + TF)$ vs $\Theta(TF)$, with both conditions for equal order stated; benchmark explicitly excludes setup | Summary, §6.2, §6.4, §6.6, §8 |
| "Distinguish a MAP path from best per-step predictions." (Milestone 5) | Objectives table; a worked input where MAP, posterior and naive all differ and the per-step answers are impossible; tested | §1.4 (Table 2), §5.4 (Table 7) |

### 10.2 Other changes since the Milestone 5 draft

- **Underflow bug found and fixed.** While implementing the NO-FEASIBLE-PATH case, we checked how often it occurs in our experiments. In the model-mismatch condition "true noise high, decoder assumes low", 2 of 3,800 Viterbi decodes had every floor's likelihood equal to 0. A reading 2 hPa from every floor mean is $z \approx 40$ at $\sigma_P = 0.05$, and $e^{-z^2/2}$ underflows to 0.0 in double precision. The true density is positive, but the old code then silently returned a fixed fallback path. We now compute emissions in log space (`truncated_normal_logpdf`), so such readings stay finite. The fix changed only that one table row (58.7% → 59.0% for Viterbi, Table 15). After re-running everything, the 189-cell main sweep and the noise-ratio, dwell and dropout experiments are byte-for-byte identical.
- **Pressure-drift experiment** (planned in Milestone 5): Section 7.7.
- **Two-row $\delta$** (planned in Milestone 5): `keep_delta=False`, tested to give identical paths (Section 6.2).
- **GPS-dropout link** (open question in Milestone 5): decided to keep dropout independent of the floor, as a stated limitation (Section 9.3).
- **Tests:** from 27 to 38. `test_edge_cases.py` covers the empty input, NIL pointers, infeasible inputs, the sparse brute-force check, two-row $\delta$, log-space emissions, the MAP-vs-per-step example and the stored predecessor counts.

### 10.3 Future work

- Drift-robust decoding: model the drift as a hidden state, or decode pressure differences.
- Learning $\pi$, $A$ and the noise levels from data with Baum-Welch.
- Re-running the timing benchmark with the final code.
- Linking GPS dropout to indoor floors as an informative signal.

---

## 11. Contribution statement

Both team members worked through the HMM formulation, the Viterbi recurrence, the correctness proofs and the hand-worked examples together, and each can explain the full project: the problem, the algorithms, the proofs, the complexity analysis, the experiments and the tradeoffs.

**Completed since the Milestone 5 draft (both members).** We reviewed the instructor's comments on Milestone 2, the Algorithm Design and Complexity checkpoint and Milestone 5, and revised the design, proofs and complexity analysis in response (Table 18). We added the edge-case handling and its tests, fixed the emission-underflow bug, implemented the two-row $\delta$ option, ran the pressure-drift experiment, re-ran and re-checked every result, and integrated everything into this report and the presentation.

**Coordination.** Most code was committed from one account, so the git history under-represents shared work. We worked in joint sessions, usually on weekends, in a single repository, rather than duplicating work through separate commits; the commit history reflects both members' work. Scheduling joint work around other courses was the main challenge, which we handled with short weekly check-ins.

**Use of outside tools.** We used AI assistance for code review, for parts of the implementation (including the edge-case handling, the log-space emission fix and the drift experiment), for checking that our reported results match the code, for revising this report, and for brainstorming. We reviewed, ran and verified all AI-assisted code and results ourselves, within the course's rules on AI use.

---

## References

[1] A. J. Viterbi, "Error bounds for convolutional codes and an asymptotically optimum decoding algorithm," *IEEE Transactions on Information Theory*, vol. 13, no. 2, pp. 260–269, 1967.

[2] G. D. Forney Jr., "The Viterbi algorithm," *Proceedings of the IEEE*, vol. 61, no. 3, pp. 268–278, 1973.

[3] L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, 1989.

[4] T. H. Cormen, C. E. Leiserson, R. L. Rivest and C. Stein, *Introduction to Algorithms*, 4th ed., MIT Press, 2022.

[5] H. Liu, H. Darabi, P. Banerjee and J. Liu, "Survey of wireless indoor positioning techniques and systems," *IEEE Transactions on Systems, Man, and Cybernetics, Part C*, vol. 37, no. 6, pp. 1067–1080, 2007.

[6] S. Vanini and S. Giordano, "Adaptive context-agnostic floor transition detection on smart mobile devices," in *Proc. IEEE PerCom Workshops*, 2013, doi:10.1109/PERCOMW.2013.6529447.

[7] H. Xia et al., "Using multiple barometers to detect the floor location of smart phones with built-in barometric sensors for indoor positioning," *Sensors*, vol. 15, no. 4, pp. 7857–7877, 2015, doi:10.3390/s150407857.

[8] U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF): barometric lapse rate of about 0.12 hPa per metre near sea level.

[9] Python Software Foundation, Python 3 standard library (`math.erf`, `random`); plots made with matplotlib.

---

## Appendix A: Reproducing every number

```
python run_submission_check.py   # 38 tests + hand-worked check
python main.py 100 --seed 42     # main sweep -> results/simulation_results.csv
python run_analysis.py --quick   # extra experiments, figures, docs/RESULTS.md
                                 # (drop --quick to also re-time the benchmark)
```

## Appendix B: Code map

| Concern | File |
|---|---|
| HMM, Viterbi (banded / dense, two-row option), naive, greedy, posterior | `hmm_model.py` |
| Simulator, log-space emission model and metrics | `simulation.py`, `gps_dropout.py`, `sim_config.py` |
| Main sweep / targeted experiments (incl. pressure drift) | `experimental_sweep.py`, `extra_experiments.py` |
| Runtime and operation counts | `runtime_benchmark.py` |
| Hand-worked example | `hand_worked_example.py` |
| Tests | `test_hmm.py`, `test_hand_worked.py`, `test_integration.py`, `test_correctness.py`, `test_edge_cases.py` |

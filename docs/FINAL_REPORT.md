# Floor-Level Localization: Sequence-Aware HMM Decoding vs. Per-Step Baselines

**Course:** CSCI 311 Algorithms Analysis, Fall 2026  
**Team:** Levi Cheptoyek, Cornelius Mulyokela  
**Date:** December 2026  
**Repository:** https://github.com/LevronC/Floor---Level-Localization

---

## Summary

We investigate how to infer which level of a multi-level parking garage a vehicle is on, at every timestep of a trip, from noisy simulated sensor readings. We model the problem as a hidden Markov model (HMM) and compare four decoders that use progressively more information: **naive snap** (the best floor for each reading alone), **greedy** tracking (adds the transition model, no lookahead), **Viterbi** decoding (the single most likely full path) and **posterior** decoding (the most likely floor at each step given all readings).

We prove that Viterbi terminates and returns a maximum-probability path, and derive exact operation counts: with a banded transition matrix (floors change by at most one level per step) Viterbi makes $(T-1)(3F-2)$ transition checks, so it is $\Theta(TF)$, the same order as naive snap. A dense matrix costs $\Theta(TF^2)$.

Over 189 simulated conditions × 100 trials, Viterbi's timestep accuracy is 18.1 percentage points above naive snap in the high-noise cells (68.3% vs 50.2%). In the end-to-end benchmark it takes about 1.35× naive's time. Naive's paths are almost never physically possible under high noise (0.9% valid), while Viterbi's always are, by construction. Targeted experiments show that the advantage comes from optimizing the whole path, grows when vehicles stay on a floor longer, and shrinks when the decoder's model is wrong. All conclusions describe algorithm behavior under our stated simulation assumptions, not real-garage performance.

---

## 1. Problem definition

### 1.1 Motivation

GNSS (GPS) is unreliable inside parking structures, but a phone's barometer can sense small changes in altitude. A single barometer reading is noisy, though: the pressure difference between adjacent garage levels (about 0.36 hPa) is comparable to sensor noise. The algorithmic question is whether reasoning over the **whole sequence** of readings, using the fact that a car can only move one level at a time, is worth its extra computation compared with deciding each timestep independently.

### 1.2 Research question

Following our instructor's framing, we ask three things:

1. **Information:** what does the sequence-aware decoder use that the per-step baseline does not?
2. **Cost:** what additional computation does that require?
3. **Benefit:** under which conditions does the additional cost produce a meaningful improvement?

### 1.3 Inputs and outputs

- **States:** floors $S = \{1, \dots, F\}$; the hidden floor at time $t$ is $q_t$.
- **Input:**
  - An observation sequence $o_1, \dots, o_T$ with $o_t = (P_t, G_t, C_t, d_t)$: barometric pressure (hPa), normalized GPS signal strength in $[0, 1]$, a turn-count proxy, and a GPS-dropout flag.
  - An HMM $\lambda = (\pi, A, b)$: initial distribution $\pi_j = P(q_1 = j)$, transition matrix $A_{ij} = P(q_t = j \mid q_{t-1} = i)$, and emission densities $b_j(o) = p(o_t = o \mid q_t = j)$.
- **Output:** a floor sequence $\hat q_1, \dots, \hat q_T \in S^T$.

### 1.4 Preconditions and assumptions

For the algorithms to be well defined and correct:

- **P1.** $\pi$ is a probability vector and every row of $A$ is a probability vector.
- **P2.** The emission function returns a non-negative value and terminates for every $(j, o)$.
- **P3 (Markov / conditional independence).** $q_t$ depends only on $q_{t-1}$, and $o_t$ depends only on $q_t$. This is the assumption that makes the path probability factor into per-step terms.
- **P4 (banded transitions, for the $O(TF)$ bound only).** $A_{ij} = 0$ whenever $|i - j| > 1$. The implementation checks this when the model is built (`HMM.is_banded`) and falls back to scanning all predecessors when it does not hold, so P4 affects running time, not correctness.

For the *comparison* to be meaningful, we also assume that in the main sweep the decoder knows the simulator's true $\pi$, $A$ and noise levels. Section 6.5 relaxes this deliberately.

---

## 2. Simulation design

Simulated data lets us vary one factor at a time, which is what an algorithmic comparison needs. Full details are in [SIMULATION.md](SIMULATION.md). Parameter magnitudes are stylized, not calibrated to a particular garage.

**Floor process.** Trips start on floor 1 with probability 0.9 (floor 2 otherwise). Transitions are banded:

- interior floors stay with probability 0.7, go up with 0.2, and go down with 0.1;
- the end floors stay with 0.8 and otherwise move to their single neighbor.

**Sensors.** Each sensor reading is drawn from a truncated Gaussian around a floor-specific mean:

| Channel | Mean on floor $j$ | Notes |
|---|---|---|
| Pressure | $1013.25 - 0.36\,(j-1)$ hPa | ~0.12 hPa/m standard lapse rate × 3 m per floor |
| GPS strength | 0.85 on the roof (floor $F$), 0.10 indoors | Truncated to $[0, 1]$ |
| Turn count | 0.3 on the roof, 0.8 indoors | Truncated to $[0, 10]$ |

The noise tiers set $(\sigma_P, \sigma_G, \sigma_C)$ to (0.05, 0.05, 0.08) for low, (0.20, 0.15, 0.25) for medium, and (0.50, 0.30, 0.50) for high. Only pressure distinguishes indoor floors from one another; GPS and turn count only separate the roof from covered levels.

**GPS dropout.** With duration $D = 1$, each step loses GPS independently with probability $p_{\text{drop}}$. With $D > 1$, a burst of exactly $D$ steps starts with probability $p_{\text{drop}}$ whenever the previous burst has ended (followed by at least one step of GPS). During dropout the decoder treats the GPS likelihood as uninformative (constant).

**Main sweep.**

- Floors $F \in \{3, 5, 8\}$
- Trip length $T \in \{20, 50, 100\}$
- Dropout rate $p_{\text{drop}} \in \{0, 0.3, 0.6\}$
- Burst length $D \in \{1, 3, 5\}$, varied only when $p_{\text{drop}} > 0$
- Noise tier: low, medium, high

That gives 189 distinct cells, each run for 100 trials seeded deterministically from a master seed of 42. Every decoder is run on the same trips.

---

## 3. Algorithms

All four decoders are implemented from scratch in `hmm_model.py`, using only the Python standard library. They share the same model $\lambda$; they differ only in how much of it, and of the observation sequence, they use.

| | Naive | Greedy | Viterbi | Posterior |
|---|:-:|:-:|:-:|:-:|
| Uses the current reading | ✓ | ✓ | ✓ | ✓ |
| Uses $\pi$ and $A$ | | ✓ | ✓ | ✓ |
| Uses past readings | | via its own past choices | ✓ | ✓ |
| Uses future readings | | | ✓ | ✓ |
| Objective | best floor for $o_t$ alone | locally best next floor | most probable **path** | most probable floor **at each $t$** |

### 3.1 Naive snap (baseline)

```
NAIVE(b, o[1..T])
  for t in 1..T:
    q[t] ← argmax over j in 1..F of b[j](o[t])
  return q
```

### 3.2 Greedy constrained tracking

```
GREEDY(π, A, b, o[1..T])
  q[1] ← argmax over j of  log π[j] + log b[j](o[1])
  for t in 2..T:
    q[t] ← argmax over j with A[q[t−1]][j] > 0 of  log A[q[t−1]][j] + log b[j](o[t])
  return q
```

Greedy knows the transition model but commits to each floor immediately and can never revise an earlier choice. Comparing it with Viterbi isolates the value of *global* optimization from the value of merely *knowing* $A$.

### 3.3 Viterbi decoding

Define the log-score of a partial path $q_{1:t}$:

$$
\mathrm{score}(q_{1:t}) = \log \pi_{q_1} + \log b_{q_1}(o_1) + \sum_{s=2}^{t} \bigl[\log A_{q_{s-1} q_s} + \log b_{q_s}(o_s)\bigr] = \log P(q_{1:t}, o_{1:t}),
$$

with $\log 0 = -\infty$. Let $N(j) = \{\, i : A_{ij} > 0 \,\}$ be the predecessors of floor $j$. Viterbi fills a table $\delta_t(j)$ and back-pointers $\psi_t(j)$:

```
VITERBI(π, A, b, o[1..T])
  for j in 1..F:                                   ▷ initialization
    δ[1][j] ← log π[j] + log b[j](o[1])
  for t in 2..T:                                   ▷ recursion
    for j in 1..F:
      i* ← argmax over i in N(j) of  δ[t−1][i] + log A[i][j]
      δ[t][j] ← δ[t−1][i*] + log A[i*][j] + log b[j](o[t])
      ψ[t][j] ← i*
  q[T] ← argmax over j of δ[T][j]                  ▷ termination
  for t in T−1 down to 1:                          ▷ backtracking
    q[t] ← ψ[t+1][q[t+1]]
  return q
```

When $A$ is banded, the implementation enumerates only $i \in \{j-1, j, j+1\}$ when building $N(j)$, so $|N(j)| \le 3$. Otherwise it scans all $F$ states. Working in log space turns products of many small probabilities into sums, avoiding floating-point underflow on long trips.

### 3.4 Posterior (forward-backward) decoding

```
POSTERIOR(π, A, b, o[1..T])
  α̂[1][j] ← π[j]·b[j](o[1]);   c[1] ← Σ_j α̂[1][j];   α̂[1] ← α̂[1] / c[1]
  for t in 2..T:
    α̂[t][j] ← b[j](o[t]) · Σ_{i in N(j)} α̂[t−1][i]·A[i][j];   c[t] ← Σ_j α̂[t][j];   α̂[t] ← α̂[t] / c[t]
  β̂[T][i] ← 1
  for t in T−1 down to 1:
    β̂[t][i] ← Σ_{j : A[i][j] > 0} A[i][j]·b[j](o[t+1])·β̂[t+1][j] / c[t+1]
  for t in 1..T:
    γ[t][j] ← α̂[t][j]·β̂[t][j] / Σ_k α̂[t][k]·β̂[t][k];   q[t] ← argmax_j γ[t][j]
  return q
```

The per-step scale factors $c_t$ keep every value in $[0, 1]$, so a 2,000-step trip does not underflow (tested).

### 3.5 Hand-worked example

We use a discrete 3-floor model with $\pi = (0.6, 0.3, 0.1)$, a banded $A$ (rows $(0.8, 0.2, 0)$, $(0.1, 0.7, 0.2)$, $(0, 0.3, 0.7)$) and three observation symbols. The observations are Low, High, Mid. The trellis values $e^{\delta_t(j)}$ are:

| | t = 1 (Low) | t = 2 (High) | t = 3 (Mid) |
|---|---|---|---|
| Floor 3 | 0.01 | 0.0072 (from 2) | 0.001512 (from 3) |
| Floor 2 | 0.06 | **0.0168** (from 1) | **0.007056** (from 2) |
| Floor 1 | **0.42** | 0.0336 (from 1) | 0.005376 (from 1) |

For example, $\delta_2(2) = \max(0.42 \cdot 0.2,\ 0.06 \cdot 0.7,\ 0.01 \cdot 0.3) \cdot b_2(\text{High}) = 0.084 \cdot 0.2 = 0.0168$.

Backtracking from the largest final value (floor 2) gives the Viterbi path $[1, 2, 2]$. The three other decoders give:

- **Naive:** $[1, 3, 2]$, an impossible jump from floor 1 to floor 3.
- **Greedy:** $[1, 1, 1]$. Its path probability is 0.005376, lower than Viterbi's 0.007056, which shows greedy is not optimal.
- **Posterior:** checked against brute-force enumeration.

All table entries are asserted in `test_hand_worked.py`.

---

## 4. Termination and correctness

### 4.1 Termination

**Claim.** Under P2, each decoder halts after a number of steps bounded by a function of $T$ and $F$ alone.

**Proof.** Every loop in the four procedures is a `for` loop over a range fixed before the loop starts: $1..F$, $2..T$, $T-1$ down to $1$, or a predecessor set $N(j) \subseteq S$ (or a successor set), whose size is at most $F$. No loop body changes its loop's bounds or index, and the procedures contain no recursion and no `while` loops. Each loop body does a constant number of arithmetic operations and comparisons, plus calls to $b_j(\cdot)$, which terminate by P2. The total number of loop iterations is therefore bounded; Section 5 counts them exactly. Backtracking runs exactly $T - 1$ iterations, and each one reads a $\psi$ entry written during the recursion, so no lookup is missing. $\square$

The number of iterations does not depend on the observation values, so the best, worst and average cases are identical for all four decoders (Section 5.5).

### 4.2 Correctness of Viterbi

**Claim.** Under P1 to P3, `VITERBI` returns a path $\hat q$ with $\mathrm{score}(\hat q) = \max_{q \in S^T} \mathrm{score}(q)$. Since $\log$ is increasing and $P(q \mid o) = P(q, o)/P(o)$ with $P(o)$ fixed, $\hat q$ is a maximum a posteriori (MAP) floor sequence.

**Invariant.** For every $t \in \{1, \dots, T\}$ and $j \in S$:

$$
\delta_t(j) = \max_{q_{1:t} \,:\, q_t = j} \mathrm{score}(q_{1:t}).
$$

That is, $\delta_t(j)$ is the best log-score of any partial path that ends on floor $j$ at time $t$.

*Base case ($t = 1$).* The only path of length 1 ending at $j$ is $(j)$, and its score is $\log \pi_j + \log b_j(o_1) = \delta_1(j)$.

*Inductive step.* Assume the invariant holds at $t - 1$. Every path $q_{1:t}$ with $q_t = j$ consists of a prefix $q_{1:t-1}$ ending at some floor $i$, followed by $j$. By P3 its score splits as

$$
\mathrm{score}(q_{1:t}) = \mathrm{score}(q_{1:t-1}) + \log A_{ij} + \log b_j(o_t).
$$

The last two terms depend only on $i$ and $j$, so maximizing over all paths ending at $j$ is the same as first maximizing over prefixes ending at each $i$, then over $i$ (optimal substructure):

$$
\max_{q_{1:t}:\,q_t=j} \mathrm{score} = \max_{i \in S} \Bigl[\max_{q_{1:t-1}:\,q_{t-1}=i} \mathrm{score}(q_{1:t-1}) + \log A_{ij}\Bigr] + \log b_j(o_t) = \max_{i \in S}\bigl[\delta_{t-1}(i) + \log A_{ij}\bigr] + \log b_j(o_t),
$$

where the last equality uses the inductive hypothesis. Restricting the maximum to $N(j)$ changes nothing: for $i \notin N(j)$ we have $A_{ij} = 0$, so the term is $-\infty$ and cannot exceed any other term. If every term is $-\infty$, both sides equal $-\infty$. This is exactly how the code computes $\delta_t(j)$, so the invariant holds at $t$.

**Backtracking returns an optimal path.** At $t = T$ the invariant gives $\max_j \delta_T(j) = \max_q \mathrm{score}(q)$, and the code picks $\hat q_T$ that attains it. We show by backward induction that the reconstructed suffix is consistent: for each $t$, $\psi_{t+1}(\hat q_{t+1})$ is a predecessor $i^*$ that attains the maximum in the recurrence for $\delta_{t+1}(\hat q_{t+1})$. Hence

$$
\delta_{t+1}(\hat q_{t+1}) = \delta_t(\hat q_t) + \log A_{\hat q_t \hat q_{t+1}} + \log b_{\hat q_{t+1}}(o_{t+1}).
$$

Summing this identity for $t = 1, \dots, T-1$ telescopes to $\mathrm{score}(\hat q) = \delta_T(\hat q_T)$, which is the maximum. $\square$

**Remarks.**

- *Ties:* any maximizer is a valid MAP path; the code keeps the first.
- *Impossible observations:* if every path has probability 0, every $\delta_T(j) = -\infty$, the MAP path is undefined, and the code falls back to a fixed path.
- *Physical validity:* every consecutive pair in $\hat q$ has $A_{\hat q_t \hat q_{t+1}} > 0$ whenever the maximum is finite. With a banded $A$, this means Viterbi's output never jumps more than one floor. That property is guaranteed by construction, not an empirical finding.

**Implementation evidence.** `test_correctness.py` compares Viterbi with exhaustive enumeration of all $F^T$ paths on 200 random banded HMMs and 200 random dense HMMs ($F \le 4$, $T \le 6$), plus 400 more in dense mode. It found no mismatches. The same test caught a real bug in our first version: the code always restricted the max to $\{j-1, j, j+1\}$, even when $A$ was not banded, and returned a suboptimal path in 183 of 300 dense cases. The fix restricts the scan only when $A$ is verified to be banded, which is exactly the condition under which the proof above allows it.

### 4.3 Correctness of the other decoders

- **Naive snap** returns, for each $t$ separately, a floor maximizing $b_j(o_t)$. This is the per-step maximum-likelihood estimate and holds trivially by the definition of argmax. Because each step is decided separately, nothing ties consecutive steps together, so physical validity is not guaranteed.
- **Greedy** returns a physically valid path, because it only ever chooses $j$ with $A_{q_{t-1} j} > 0$. It makes no optimality claim: the hand-worked example is a counterexample, and `test_correctness.py` checks that its score never exceeds Viterbi's.
- **Posterior decoding.**
  - *Unscaled forward and backward variables.* Let $\alpha_t(j) = P(o_{1:t}, q_t = j)$ and $\beta_t(i) = P(o_{t+1:T} \mid q_t = i)$. By P3, these satisfy the forward and backward recurrences in Section 3.4 when the scale factors are left out.
  - *Effect of scaling.* By induction on $t$, the scaled values satisfy $\hat\alpha_t(j) = \alpha_t(j) / P(o_{1:t})$. Similarly, $\hat\beta_t(i) = \beta_t(i) / P(o_{t+1:T} \mid o_{1:t})$. So $\hat\alpha_t(j)\,\hat\beta_t(j)$ is proportional to $\alpha_t(j)\,\beta_t(j) = P(q_t = j, o_{1:T})$, with a factor that does not depend on $j$. Normalizing over $j$ therefore gives the exact posterior $\gamma_t(j) = P(q_t = j \mid o_{1:T})$.
  - *What it optimizes.* The expected number of correctly labelled steps is $E\bigl[\sum_t \mathbf 1(\hat q_t = q_t) \mid o\bigr] = \sum_t \gamma_t(\hat q_t)$. Each term is maximized independently by $\hat q_t = \arg\max_j \gamma_t(j)$. Posterior decoding is therefore the optimal decoder for **expected timestep accuracy**, while Viterbi is optimal for the probability of the **entire path**.
  - *Consequence.* This predicts the experimental result in Section 6.2: posterior decoding scores slightly higher per step, but its path can contain a transition with $A_{ij} = 0$.
  - *Testing.* The marginals are checked against brute-force enumeration in `test_correctness.py`.

---

## 5. Complexity analysis

Let $E$ be the cost of one emission evaluation $b_j(o_t)$. In our simulator, $E$ is three truncated-normal densities, about six `erf` calls and three `exp` calls, a cost independent of $T$ and $F$. Let $c$ denote other constant-cost work: an addition, a comparison, a logarithm, or a table read or write.

### 5.1 Size of the predecessor sets

For a banded $A$ whose band entries are all positive, floor 1 has predecessors $\{1, 2\}$, floor $F$ has $\{F-1, F\}$, and each of the $F - 2$ interior floors has three. Therefore

$$
\sum_{j=1}^{F} |N(j)| = 2 + 2 + 3(F - 2) = 3F - 2.
$$

The same count applies to successor sets. For a dense $A$ the sum is $F^2$.

### 5.2 Viterbi

| Phase | Emission evaluations | Transition checks | Other work |
|---|---|---|---|
| Build $N(\cdot)$, check banded | – | – | $\Theta(F^2)$ once (reads $A$) |
| Initialization | $F$ | – | $\Theta(F)$ |
| Recursion, $t = 2..T$ | $(T-1)F$ | $(T-1)\sum_j \lvert N(j)\rvert$ | $\Theta(TF)$ table writes |
| Termination | – | – | $\Theta(F)$ |
| Backtracking | – | – | $\Theta(T)$ |

Adding the rows gives:

$$
T_{\text{Vit}}^{\text{banded}}(T, F) = TF \cdot E + (T-1)(3F-2)\cdot c + \Theta(F^2 + TF) = \Theta(TF + F^2),
$$

$$
T_{\text{Vit}}^{\text{dense}}(T, F) = TF \cdot E + (T-1)F^2 \cdot c + \Theta(TF) = \Theta(TF^2).
$$

The one-time $\Theta(F^2)$ term is the cost of reading the $F \times F$ input matrix. It is dominated whenever $T \ge F$, which holds for every condition we test. So banded Viterbi is $\Theta(TF)$ in practice. `test_correctness.py` asserts the exact counts ($TF$ emission evaluations, and $(T-1)(3F-2)$ versus $(T-1)F^2$ transition checks) for $F \in \{3, 8, 20\}$.

**Space.** The tables $\delta$ and $\psi$ each hold $T \times F$ entries, so space is $\Theta(TF)$, plus $\Theta(T)$ for the output path.

- Keeping only two rows of $\delta$ would reduce that table to $\Theta(F)$.
- $\psi$ must be kept in full for backtracking, unless one recomputes parts of it with checkpointing, trading time for memory.
- Our implementation keeps full $\delta$ so the hand-worked trellis can be verified.

### 5.3 Naive, greedy and posterior

- **Naive:** $T \cdot F$ emission evaluations and comparisons. Time $\Theta(TF)$; space $\Theta(T)$ for the output.
- **Greedy:** $F$ evaluations at $t = 1$, then at most 3 per step for a banded $A$. Time $\Theta(T + F)$; space $\Theta(T)$. It is the only decoder that does not evaluate every $b_j(o_t)$.
- **Posterior:**
  - Building the emission table: $TF$ evaluations.
  - Forward pass: $(T-1)(3F-2)$ multiply-adds.
  - Backward pass: $(T-1)(3F-2)$ multiply-adds.
  - Normalization: $\Theta(TF)$.
  - Total: time $\Theta(TF)$ banded, $\Theta(TF^2)$ dense; space $\Theta(TF)$ for $\hat\alpha$, $\hat\beta$ and the emission table.

### 5.4 What the extra information costs

Naive snap and banded Viterbi both evaluate exactly $TF$ emissions, so they have the **same asymptotic order**. Viterbi's extra work, the $(T-1)(3F-2)$ transition checks and the $\delta$/$\psi$ bookkeeping, changes only the constant factor and the memory ($\Theta(TF)$ versus $\Theta(T)$). This gives two predictions:

1. **Decoder work alone:** Viterbi's time divided by naive's should be roughly constant in $F$.
2. **End to end:** that ratio should approach $(E + c_{\text{Vit}}) / (E + c_{\text{naive}})$, which is close to 1 when the emission cost $E$ dominates.

The banded structure itself is worth a factor of about $F^2 / (3F - 2) \approx F/3$ in transition checks.

### 5.5 Best, worst and average case

None of the loop bounds depends on the observation values or on which branch of a comparison is taken. Every input of size $(T, F)$ therefore costs the same number of operations, and the best, worst and average cases coincide for all four decoders.

### 5.6 Measured cost vs. theory

`runtime_benchmark.py` times each decoder at $T = 400$ for $F$ from 3 to 64. Each timing is the best of three timed batches. It times two modes: with emissions evaluated inside the decoder (end to end), and with emissions precomputed, which isolates the decoder's own work. Operation counts are recorded alongside the timings.

| F | Transition checks: banded | Transition checks: dense | Decoder-only time: Viterbi / naive | Decoder-only time: dense / banded | End-to-end time: Viterbi / naive |
|---|---|---|---|---|---|
| 3 | 2,793 | 3,591 | 6.1× | 1.1× | 1.32× |
| 8 | 8,778 | 25,536 | 8.0× | 2.0× | 1.35× |
| 16 | 18,354 | 102,144 | 9.1× | 3.4× | 1.36× |
| 32 | 37,506 | 408,576 | 9.8× | 6.1× | 1.38× |
| 64 | 75,810 | 1,634,304 | 10.4× | 11.7× | 1.37× |

![Figure 1: Decoder-only time per trip vs. number of floors F at T = 400 (emissions precomputed, log-log axes). Naive and banded Viterbi run parallel (same order); dense Viterbi pulls away.](../figures/runtime_dp_only.png)

![Figure 2: End-to-end time per trip, including emission evaluation. Emission cost dominates, so naive and Viterbi stay within 1.4× of each other.](../figures/runtime_end_to_end.png)

**Interpretation.**

- *Viterbi vs. naive.* The decoder-only ratio levels off at about 10× rather than growing with $F$, consistent with both being $\Theta(TF)$. It rises a little at small $F$ because the boundary floors, which have only two predecessors, make up a larger share of the work.
- *Dense vs. banded.* This ratio roughly doubles each time $F$ doubles, which is the linear-in-$F$ growth predicted by $F^2/(3F-2)$. Its slope is below $F/3$ because every $(t, j)$ cell also has fixed per-cell work (an emission lookup and table writes) that is the same in both versions.
- *End to end.* The ratio stays at 1.32–1.38×, as predicted, because evaluating the $TF$ Gaussian emissions dominates both algorithms.
- *Caveat.* Wall-clock time is only supporting evidence. The asymptotic claims rest on the derivation and the exact counts.

---

## 6. Experimental methodology and results

### 6.1 Methodology

- **Trials and pairing.** Each main-sweep cell runs 100 trials. In each trial a fresh true path and observation sequence is generated, then decoded by all four decoders on the same data (a paired comparison).
- **Metrics.**
  - Timestep accuracy: the fraction of $t$ with $\hat q_t = q_t$.
  - Full-path validity: no consecutive pair differs by more than one floor.
  - Illegal jumps per 100 steps.
  - Effective dropout fraction: the fraction of steps actually without GPS.
- **Uncertainty.** Uncertainty is reported as a 95% confidence interval over trials. For averages across cells we use $\pm 1.96\sqrt{\sum_i s_i^2 / n_i}\,/\,k$ for $k$ independent cells, where $s_i$ is cell $i$'s sample standard deviation and $n_i$ its number of trials.
- **Targeted experiments.** These use $F = 5$, $T = 100$ and 200 paired trials per condition (`extra_experiments.py`).
- **Reproducibility.** Every run is seeded; re-running the pipeline reproduces every CSV byte for byte.

### 6.2 Information: what does sequence decoding buy?

| Noise tier | Viterbi | Posterior | Greedy | Naive | Viterbi − Naive |
|---|---|---|---|---|---|
| low | 100.0% | 100.0% | 100.0% | 100.0% | +0.0 pp |
| medium | 88.9% ± 0.2 | 89.3% ± 0.2 | 82.0% ± 0.2 | 77.3% ± 0.2 | +11.7 pp |
| high | 68.3% ± 0.3 | 70.5% ± 0.3 | 49.2% ± 0.4 | 50.2% ± 0.3 | +18.1 pp |

![Figure 3: Timestep accuracy by noise tier, averaged over all main-sweep cells (95% confidence intervals).](../figures/accuracy_vs_noise.png)

![Figure 4: Timestep accuracy as pressure noise grows relative to one floor of pressure (F = 5, T = 100, 200 paired trials, 95% CI).](../figures/noise_ratio_accuracy.png)

The low tier is too easy to separate the decoders, so we also swept noise continuously as a ratio $\sigma_P / 0.36$ hPa (Figure 4). Five findings:

- **Where the gap opens.** It opens near a ratio of 0.3. At a ratio of 1.0, where the noise equals one floor's worth of pressure, Viterbi reaches 77.1% and naive 58.1%.
- **Greedy matches naive at high noise.** Greedy has the same model as Viterbi but no lookahead, and at high noise it is no better than naive (49.2% vs 50.2%). Most of Viterbi's gain therefore comes from **optimizing over the whole sequence**, not from merely knowing $A$.
- **Posterior beats Viterbi per step.** Posterior decoding is 0.4–2.2 pp above Viterbi on timestep accuracy, exactly as Section 4.3 predicts.
- **Garage height.** The gain grows with the number of floors. At high noise it is +13.7 pp for $F = 3$ (74.4% vs 60.7%), +18.8 pp for $F = 5$ (67.4% vs 48.6%), and +21.8 pp for $F = 8$ (63.2% vs 41.4%). More floors means more ways for a single noisy reading to point at the wrong level.
- **Trip length.** Trip length barely matters: averaged over the medium and high cells, the gain is 15.1, 15.2 and 14.4 pp for $T = 20$, 50 and 100. Viterbi's advantage at any step comes from nearby readings within the current floor visit, not from the total length of the trip (Figure 5).

![Figure 5: Viterbi − naive accuracy gain by trip length at medium noise. The gain does not grow with T.](../figures/accuracy_gain_vs_trip_length.png)

**Physical validity.** Viterbi and greedy are always valid, by construction (Section 4.2). Naive is not:

| Noise tier | Naive paths fully valid | Naive illegal jumps / 100 steps |
|---|---|---|
| low | 99.7% | 0.007 |
| medium | 14.7% | 6.8 |
| high | 0.9% | 27.1 |

Posterior decoding can in principle produce an illegal jump, but 99.8% of its high-noise paths were valid.

![Figure 6: Illegal floor jumps (more than one level in one step) per 100 steps, by noise tier. Viterbi and greedy are zero by construction.](../figures/validity_vs_noise.png)

### 6.3 Cost

See Section 5.6. End to end, sequence decoding costs about 1.35× naive's time and $\Theta(TF)$ instead of $\Theta(T)$ memory. A dense transition model would cost $\Theta(TF^2)$ (11.7× slower at $F = 64$).

### 6.4 Benefit: when does it pay off?

**Floor dwell time.** We set the true and assumed $P(\text{stay}) = s$ equal and vary $s$; the expected time on a floor is $1/(1-s)$ steps.

| Expected dwell (steps) | 2 | 3.3 | 6.7 | 20 | 100 |
|---|---|---|---|---|---|
| Gain, medium noise (pp) | +9.4 | +11.4 | +17.8 | +24.0 | +24.8 |
| Gain, high noise (pp) | +15.0 | +19.1 | +26.0 | +39.1 | +42.8 |

![Figure 7: Viterbi − naive accuracy gain vs. expected time spent on a floor (95% CI).](../figures/dwell_gain.png)

Naive ignores $A$, so its accuracy barely changes. Viterbi effectively pools all readings from a floor visit, so longer visits give it more evidence. Our default simulator changes floor every 3–4 steps, which is close to the least favorable end of this range.

**GPS dropout.**

| Duration $D$ (cells with $p_{\text{drop}} > 0$) | 1 (i.i.d.) | 3 | 5 |
|---|---|---|---|
| Fraction of steps without GPS | 45.0% | 56.0% | 67.6% |
| Viterbi accuracy | 86.0% | 85.5% | 85.1% |
| Naive accuracy | 76.1% | 75.6% | 74.9% |

Dropout moves the averages very little, and the targeted experiment explains why:

- **Mostly a roof effect.** GPS only separates the roof from covered levels. At medium noise, losing GPS entirely lowers Viterbi's accuracy on roof steps from 99.9% to 93.8%, but on indoor steps only from 87.6% to 85.9%.
- **Coverage, not burst shape.** Settings with equal coverage give equal accuracy. Bursts of 5 at $p_{\text{drop}} = 0.3$ (59.3% of steps without GPS) give Viterbi 89.3%; i.i.d. dropout at $p_{\text{drop}} = 0.6$ (59.8% without GPS) gives 89.4%. The decoder treats each dropout step as an uninformative GPS reading, so how the outages are grouped has no separate effect.

![Figure 8: Accuracy on roof vs. indoor timesteps as the fraction of steps without GPS grows. Dropout mainly costs roof accuracy.](../figures/dropout_roof_vs_indoor.png)

### 6.5 Model mismatch

In the main sweep the decoder knows the true model. Here we deliberately give it the wrong one.

| True setting | Decoder assumes | Viterbi | Posterior | Greedy | Naive |
|---|---|---|---|---|---|
| noise: medium | medium ✓ | 89.8% | 90.2% | 83.7% | 78.9% |
| noise: medium | low | 84.6% | 84.6% | 81.1% | 78.7% |
| noise: medium | high | 80.4% | 83.3% | 37.9% | 78.0% |
| noise: high | high ✓ | 70.6% | 72.4% | 52.5% | 51.9% |
| noise: high | low | 58.7% | 58.8% | 55.3% | 50.4% |
| noise: low | high | 84.1% | 85.6% | 18.9% | **100.0%** |
| P(stay) 0.7, high noise | 0.7 ✓ | 67.3% | 69.3% | 50.6% | 47.4% |
| P(stay) 0.7, high noise | 0.33 | 56.1% | 63.4% | 53.8% | 47.4% |
| P(stay) 0.7, high noise | 0.98 | 57.2% | 59.8% | 7.9% | 47.4% |

![Figure 9: Accuracy when the decoder assumes the wrong P(stay); the true value is 0.7 (dashed line). 95% CI.](../figures/model_mismatch_transition.png)

- **Viterbi degrades but still wins.** Viterbi loses accuracy under every mismatch, yet it still beats naive whenever the true noise is medium or high.
- **The failure case.** It fails when the sensors are actually precise but the decoder assumes they are noisy (84.1% vs naive's 100%). The decoder then trusts $A$ over clear evidence.
- **Greedy is fragile.** An over-sticky $A$ traps it on one floor, because it can never revise a choice.
- **Posterior decoding** is the most robust of the four.

The full table is in [RESULTS.md](RESULTS.md) §6.

---

## 7. Interpretation and tradeoffs

**Answers to the three questions.**

1. **Information.** Viterbi adds the transition model and every other reading in the trip, combined through dynamic programming into one globally optimal path. Greedy, which adds the transition model alone, gains little, so the *global* optimization is what matters.
2. **Cost.** The extra information costs only a constant factor and memory. Banded Viterbi is $\Theta(TF)$, the same order as naive, and about 1.35× slower end to end because emission evaluation dominates. Space grows from $\Theta(T)$ to $\Theta(TF)$. Without the banded structure the cost becomes $\Theta(TF^2)$.
3. **Benefit.** The gain is meaningful when single readings are ambiguous (pressure noise of roughly a third of a floor or more), when floors persist for several steps, when the garage has more floors, and when the model is roughly right. It vanishes when sensors already separate floors, and it can turn negative when the decoder badly over-estimates noise.

**When to prefer each decoder.**

- **Naive** is adequate only with precise sensors.
- **Viterbi** is the right choice when a physically consistent trajectory is needed, for example for navigation or for parking-spot recall.
- **Posterior decoding** is better when only per-step accuracy matters and an occasional impossible transition is acceptable.
- **Greedy** is the cheapest decoder that respects the transition model, and the only one usable online without delay, but it is fragile.

**Theory vs. observation.** Every prediction from Sections 4 and 5 was confirmed:

| Prediction | Section | Confirmed in |
|---|---|---|
| Viterbi paths are always physically valid | 4.2 | Every trial |
| Posterior beats Viterbi on per-step accuracy | 4.3 | §6.2 |
| Viterbi and naive have the same order, a roughly constant decoder-only ratio, and an end-to-end ratio near 1 | 5.4 | §5.6 |
| The dense/banded ratio grows linearly in $F$ | 5.4 | §5.6 |

One belief from our proposal was *not* supported: we expected longer trips to favor Viterbi, but the gain is flat in $T$ (Section 6.2).

## 8. Limitations

- Sensors are simulated with stylized parameters. We make no claims about deployed garage accuracy.
- Pressure is absolute with a known sea-level reference. Real barometers drift with weather by several hPa per day, which would require modeling pressure differences or drift.
- GPS dropout is independent of the floor, even though in reality outages are themselves evidence of being indoors.
- In the main sweep the decoder knows the true model. Learning $\pi$, $A$ and the noise levels from data (Baum-Welch) is not implemented.
- Time is discrete, and there is no map, IMU or Wi-Fi/BLE fusion.
- The brute-force correctness tests cover small instances ($F \le 4$, $T \le 6$). Larger instances rely on the proof.

## 9. Conclusion

Sequence-aware decoding is worth its cost for floor localization under our assumptions:

- Viterbi provably returns the most probable floor sequence.
- It never produces a physically impossible path.
- Given a banded transition model it has the same asymptotic cost as per-step decoding.
- Its accuracy gain (up to +18 pp averaged over the high-noise cells, and over +40 pp when vehicles stay on floors longer) is largest exactly where per-step decisions are least reliable.

The comparison with greedy and posterior decoding pins down where the gain comes from: optimizing over the whole sequence, rather than merely knowing the transition model.

---

## 10. Contribution statement

Both team members worked through the HMM formulation, the Viterbi recurrence and the hand-worked example together, and each can explain the full project: the problem, the algorithms, the proofs, the complexity analysis, the experiments and the tradeoffs.

We worked as one integrated team rather than splitting the project into separate pieces. Both of us contributed to every component:

- **Problem and scope:** framing the research question around information, cost and benefit, and choosing the simulation approach.
- **Implementation:** the simulator and GPS-dropout model, the four decoders, the experiment pipeline and the tests.
- **Analysis:** the termination and correctness proofs, the complexity derivation, and the hand-worked example.
- **Evaluation and communication:** running and interpreting the experiments, writing this report, and preparing the presentation (speaker split in `docs/PRESENTATION.md`).

**Use of outside tools:** We used AI assistance for code review, for parts of the implementation, for checking that our test results were accurate, and for brainstorming. We reviewed, ran and verified all AI-assisted code and results ourselves.

---

## 11. References

1. A. J. Viterbi, "Error bounds for convolutional codes and an asymptotically optimum decoding algorithm," *IEEE Transactions on Information Theory*, vol. 13, no. 2, pp. 260–269, 1967.
2. G. D. Forney Jr., "The Viterbi algorithm," *Proceedings of the IEEE*, vol. 61, no. 3, pp. 268–278, 1973.
3. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, 1989. (Forward-backward, scaling, and posterior vs. Viterbi decoding.)
4. T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein, *Introduction to Algorithms*, 4th ed., MIT Press, 2022. (Dynamic programming and optimal substructure.)
5. H. Liu, H. Darabi, P. Banerjee, J. Liu, "Survey of wireless indoor positioning techniques and systems," *IEEE Transactions on Systems, Man, and Cybernetics, Part C*, vol. 37, no. 6, pp. 1067–1080, 2007. (GNSS degradation indoors.)
6. S. Vanini and S. Giordano, "Adaptive context-agnostic floor transition detection on smart mobile devices," in *Proc. IEEE PerCom Workshops*, 2013, doi:10.1109/PERCOMW.2013.6529447. (Barometer-based floor-change detection on smartphones.)
7. H. Xia et al., "Using multiple barometers to detect the floor location of smart phones with built-in barometric sensors for indoor positioning," *Sensors*, vol. 15, no. 4, pp. 7857–7877, 2015, doi:10.3390/s150407857. (Weather-driven pressure drift; reference barometers per floor.)
8. Barometric lapse rate (~0.12 hPa per meter near sea level): standard-atmosphere approximation; see any atmospheric physics text, e.g. the U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF).
9. Python Software Foundation, Python 3 standard library (`math.erf`, `random`). Plots: matplotlib.

Additional parameter rationale: [REFERENCES.md](REFERENCES.md).

## Appendix A: Reproducing every number

```bash
python run_submission_check.py   # 27 unit/integration/brute-force tests + hand-worked check
python main.py 100 --seed 42     # main sweep -> simulation_results.csv
python run_analysis.py           # benchmark, extra experiments, figures, docs/RESULTS.md
```

## Appendix B: Code map

| Concern | File |
|---|---|
| HMM, Viterbi (banded/dense), naive, greedy, posterior | `hmm_model.py` |
| Simulator and metrics | `simulation.py`, `gps_dropout.py`, `sim_config.py` |
| Main sweep / targeted experiments | `experimental_sweep.py`, `extra_experiments.py` |
| Runtime and operation counts | `runtime_benchmark.py` |
| Tests | `test_hmm.py`, `test_hand_worked.py`, `test_integration.py`, `test_correctness.py` |

# Algorithms: HMM, Viterbi, and Naive Baseline

All decoding is implemented in `hmm_model.py` (stdlib only—no HMM library).

## Problem

Given observations \(o_{1:T}\), estimate the most likely floor sequence \(q_{1:T}\) where each \(q_t \in \{1,\ldots,F\}\).

We use a **Hidden Markov Model**:

- **Hidden states** \(q_t\) — true floor at time \(t\)  
- **Observations** \(o_t\) — sensor vector at time \(t\)  
- **Initial** \(\pi_j = P(q_1 = j)\)  
- **Transitions** \(A_{ij} = P(q_t = j \mid q_{t-1} = i)\)  
- **Emissions** \(b_j(o) = P(o_t = o \mid q_t = j)\) (density for continuous sensors)

## What each decoder uses

| | Naive snap | Viterbi |
|---|------------|---------|
| Current observation \(o_t\) | Yes | Yes |
| Transition model \(A\) | **No** | **Yes** |
| Past / future observations | **No** | **Yes** (via dynamic programming) |
| Joint path constraint | **No** | **Yes** (best full sequence) |

**Professor’s comparison axis:** Viterbi pays extra computation to use **sequential structure** (transitions + all timesteps). Naive snap is cheaper but can pick locally plausible floors that form **globally impossible** paths (e.g. jump 1 → 3 in one step).

## Naive snap (baseline)

For each timestep \(t\) independently:

\[
\hat{q}_t = \arg\max_{j \in \{1..F\}} b_j(o_t)
\]

Implementation: `naive_snap(hmm, observations)`.

- **Time:** \(O(T \cdot F)\) — one argmax over floors per step.  
- **Space:** \(O(T)\) for the output path.

## Viterbi decoding

Finds the **maximum a posteriori path** (same as ML path when \(\pi, A, B\) are fixed):

\[
q^*_{1:T} = \arg\max_{q_{1:T}} \pi_{q_1} \, b_{q_1}(o_1) \prod_{t=2}^{T} A_{q_{t-1}, q_t} \, b_{q_t}(o_t)
\]

### Log-space recurrence

Products become sums for numerical stability. Define:

\[
\delta_t(j) = \max_{q_{1:t-1}} \log P(q_{1:t-1}, q_t=j, o_{1:t})
\]

**Initialization** (\(t=1\)):

\[
\delta_1(j) = \log \pi_j + \log b_j(o_1)
\]

**Recursion** (\(t \ge 2\)): over predecessors \(N(j) = \{i : A_{ij} > 0\}\). When \(A\) is banded (every nonzero entry has \(|i-j| \le 1\), checked once in `HMM.__init__` as `is_banded`), only \(i \in \{j-1, j, j+1\}\) are scanned, so \(|N(j)| \le 3\); otherwise all \(F\) states are scanned. Restricting the scan is safe *only* because the skipped states have \(A_{ij} = 0\) and could never win the max. (An earlier version always restricted the scan, which silently returned non-optimal paths for non-banded \(A\); `test_correctness.py` now checks both cases against brute force.)

\[
\delta_t(j) = \log b_j(o_t) + \max_{i \in N(j)} \bigl[ \delta_{t-1}(i) + \log A_{ij} \bigr]
\]

Store \(\psi_t(j)\) = argmax predecessor for backtracking.

**Termination:** \(q^*_T = \arg\max_j \delta_T(j)\), then backtrack with \(\psi\).

Implementation: `viterbi_decode(hmm, observations)` returns path, `delta_table`, `psi_table`. `dense=True` scans all \(F\) predecessors (textbook \(O(TF^2)\) Viterbi), used to measure what the banded structure saves; `stats={}` records exact emission-evaluation and transition-check counts.

### Hand-worked verification

`hand_worked_example.py` runs a **discrete** 3-floor, 3-symbol example (Low / Mid / High) with fixed \(\pi\), \(A\), and emission matrix \(B\). Assertions check:

- Viterbi path \([1,2,2]\) vs naive \([1,3,2]\) (naive makes an illegal jump)  
- Trellis \(\delta\) values match pen-and-paper calculations  

Run via `python main.py` (first step) or import `run_hand_worked_example()`.

## Correctness notes

- **Viterbi** is exact for the MAP path, \(\arg\max_q P(q \mid o)\), under the Markov assumption with our tabular/log recurrence. A MAP path is not the same as the sequence of individually most probable floors (that is posterior decoding, below).  
- **Log-space** avoids underflow; `safe_log(0) = -\infty`. Emissions are also computed in log space (`truncated_normal_logpdf`), so a reading far from every floor mean stays finite instead of underflowing to 0.  
- **Edge cases** (all tested in `test_edge_cases.py`): \(T = 0\) returns an empty path; a floor with no predecessor of finite score gets \(\delta_t(j) = -\infty\) and \(\psi_t(j) = \text{None}\) (NIL); if every complete path has probability 0, `viterbi_decode` raises `NoFeasiblePathError` and reads no backpointer. When \(\max_j \delta_T(j)\) is finite, every backpointer read during backtracking is set.  
- **Predecessor set** `get_predecessors(j)` returns \(\{i : A_{ij} > 0\}\), scanning only adjacent floors when \(A\) is banded.
- **Evidence:** `test_correctness.py` compares Viterbi with exhaustive search over all \(F^T\) paths on 200 random banded and 200 random dense HMMs per test (banded mode, automatic general mode, and `dense=True`).

## Complexity (this implementation)

Let \(F\) = floors, \(T\) = trip length, \(|N(j)| \le 3\) for banded garages.

| Algorithm | Time | Space |
|-----------|------|-------|
| Naive snap | \(\Theta(TF)\), no setup | \(O(T)\) |
| Greedy (constrained) | \(O(F + T \cdot \max_i |\text{succ}(i)|) = O(T + F)\) banded | \(O(T)\) |
| Viterbi (banded) | \(\Theta(F^2 + TF)\) including the one-time scan of \(A\); \(\Theta(TF)\) once the predecessor lists are built (reused across trips) or when \(T \ge F\) | \(\Theta(TF)\) for \(\delta, \psi\), plus \(\Theta(F)\) predecessor lists |
| Viterbi (dense) | \(\Theta(TF^2)\) | \(\Theta(TF + F^2)\): tables plus \(F^2\) stored predecessors |
| Posterior (forward-backward) | \(\Theta(F^2 + TF)\) banded (same setup term), \(\Theta(TF^2)\) dense | \(\Theta(TF)\) for \(\alpha, \beta\), plus \(\Theta(F)\) or \(\Theta(F^2)\) neighbor lists |

With `keep_delta=False`, Viterbi keeps only two rows of \(\delta\) (\(\Theta(F)\)); \(\psi\) still needs \(\Theta(TF)\), so total space stays \(\Theta(TF)\).

Exact counts (verified in `test_correctness.py`): every decoder except greedy evaluates \(TF\) emissions; banded Viterbi makes \((T-1)(3F-2)\) transition checks, dense Viterbi \((T-1)F^2\). Measured runtimes, with emission time separated from decoder time, are in [RESULTS.md](RESULTS.md) §4 (`runtime_benchmark.py`).

## Additional decoders (for a fairer comparison)

Both live in `hmm_model.py` and use the same \(\pi, A\), emissions as Viterbi.

- **Greedy constrained** — `greedy_constrained`: \(\hat q_1 = \arg\max_j \pi_j b_j(o_1)\), then \(\hat q_t = \arg\max_{j : A_{\hat q_{t-1} j} > 0} A_{\hat q_{t-1} j}\, b_j(o_t)\). Knows the transition model but commits immediately and never revises. Separates "knowing \(A\)" from "optimizing the whole path". On the hand-worked example it returns \([1,1,1]\).
- **Posterior (max-marginal)** — `posterior_decode`: scaled forward-backward gives \(\gamma_t(j) = P(q_t = j \mid o_{1:T})\); pick \(\arg\max_j \gamma_t(j)\) per step. This maximizes the *expected number of correct timesteps*, whereas Viterbi maximizes the probability of the *whole path*, so posterior decoding can score higher on timestep accuracy while occasionally returning a path that uses a forbidden transition. Marginals are checked against brute-force enumeration in `test_correctness.py`.

## GPS dropout in emissions

When `is_dropout` is true (or GPS is 0 in sim), continuous emission uses **flat** GPS likelihood so that timestep does not favor any floor from GPS alone. Pressure and turn channels still contribute. See `GarageSimulator.create_hmm_model` in `simulation.py`.

## Further reading (for the team)

Both teammates should be able to explain without slides:

1. Why HMM fits “floor over time” with noisy sensors.  
2. Viterbi recurrence in words (best path ending at floor \(j\)).  
3. Why naive snap fails when emissions are ambiguous but transitions are informative.  
4. Big-O above and one draw of a 3-step trellis (hand-worked example).

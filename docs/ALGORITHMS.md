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

**Recursion** (\(t \ge 2\)): only predecessors \(i \in N(j)\) with \(A_{ij} > 0\) and \(|i-j| \le 1\) in our banded graph:

\[
\delta_t(j) = \log b_j(o_t) + \max_{i \in N(j)} \bigl[ \delta_{t-1}(i) + \log A_{ij} \bigr]
\]

Store \(\psi_t(j)\) = argmax predecessor for backtracking.

**Termination:** \(q^*_T = \arg\max_j \delta_T(j)\), then backtrack with \(\psi\).

Implementation: `viterbi_decode(hmm, observations)` returns path, `delta_table`, `psi_table`.

### Hand-worked verification

`hand_worked_example.py` runs a **discrete** 3-floor, 3-symbol example (Low / Mid / High) with fixed \(\pi\), \(A\), and emission matrix \(B\). Assertions check:

- Viterbi path \([1,2,2]\) vs naive \([1,3,2]\) (naive makes an illegal jump)  
- Trellis \(\delta\) values match pen-and-paper calculations  

Run via `python main.py` (first step) or import `run_hand_worked_example()`.

## Correctness notes

- **Viterbi** is exact for the MAP path under the Markov assumption with our tabular/log recurrence.  
- **Log-space** avoids underflow; `safe_log(0) = -\infty` so impossible transitions never win unless all paths are impossible (fallback in code picks a predecessor from \(N(j)\)).  
- **Predecessor set** `get_predecessors(j)` intersects graph adjacency with \(A_{ij} > 0\).

## Complexity (this implementation)

Let \(F\) = floors, \(T\) = trip length, \(|N(j)| \le 3\) for banded garages.

| Algorithm | Time | Space |
|-----------|------|-------|
| Naive snap | \(O(TF)\) | \(O(T)\) |
| Viterbi | \(O(T F \cdot \|N(j)\|) = O(TF)\) with small constant | \(O(TF)\) for \(\delta, \psi\) tables |

Phase C will add **measured** runtimes on large \(T, F\) to complement this analysis.

## GPS dropout in emissions

When `is_dropout` is true (or GPS is 0 in sim), continuous emission uses **flat** GPS likelihood so that timestep does not favor any floor from GPS alone. Pressure and turn channels still contribute. See `GarageSimulator.create_hmm_model` in `simulation.py`.

## Further reading (for the team)

Both teammates should be able to explain without slides:

1. Why HMM fits “floor over time” with noisy sensors.  
2. Viterbi recurrence in words (best path ending at floor \(j\)).  
3. Why naive snap fails when emissions are ambiguous but transitions are informative.  
4. Big-O above and one draw of a 3-step trellis (hand-worked example).

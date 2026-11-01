import math

def safe_log(x):
    """Safely computes the natural logarithm, returning negative infinity for zero or negative values."""
    if x <= 0.0:
        return float('-inf')
    return math.log(x)

def normal_pdf(x, mu, sigma):
    """Computes the probability density function (PDF) of a standard normal distribution."""
    if sigma <= 0.0:
        return 1.0 if x == mu else 0.0
    return (1.0 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)

def normal_cdf(x, mu, sigma):
    """Computes the cumulative distribution function (CDF) of a standard normal distribution."""
    if sigma <= 0.0:
        return 1.0 if x >= mu else 0.0
    # math.erf handles the error function needed for the normal CDF
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2))))

def truncated_normal_pdf(x, mu, sigma, a, b):
    """
    Computes the PDF of a truncated normal distribution on the interval [a, b].
    If x is outside [a, b], returns 0.0.
    """
    if x < a or x > b:
        return 0.0
    
    pdf_val = normal_pdf(x, mu, sigma)
    cdf_b = normal_cdf(b, mu, sigma)
    cdf_a = normal_cdf(a, mu, sigma)
    denom = cdf_b - cdf_a
    
    if denom <= 0.0:
        # Fallback to normal PDF or uniform distribution if limits are degenerate
        return pdf_val if pdf_val > 0.0 else 1.0 / (b - a)
    
    return pdf_val / denom


def _count(stats, key, n=1):
    """Increments an optional operation counter (stats is a dict or None)."""
    if stats is not None:
        stats[key] = stats.get(key, 0) + n


class HMM:
    def __init__(self, num_floors, pi, A, emission_fn):
        """
        Initializes the Hidden Markov Model.
        
        Parameters:
        - num_floors (int): F, the number of floors S = {1, ..., F}
        - pi (list): A list of length F, where pi[j-1] is the initial probability of floor j
        - A (list of lists): F x F transition matrix where A[i-1][j-1] is transition i -> j
        - emission_fn (callable): A function emission_fn(state, obs) returning b_state(obs)
        """
        self.num_floors = num_floors
        self.pi = pi
        self.A = A
        self.emission_fn = emission_fn
        
        # Verify transition matrix dimensions
        assert len(pi) == num_floors, "pi size must match number of floors"
        assert len(A) == num_floors, "A row size must match number of floors"
        for row in A:
            assert len(row) == num_floors, "A column size must match number of floors"

        # Banded = every nonzero transition moves at most one floor. Only then is it
        # safe to restrict the Viterbi max to {j-1, j, j+1}; otherwise we fall back to
        # scanning all F predecessors so the decoder stays exact for any A.
        self.is_banded = all(
            A[i][j] == 0.0
            for i in range(num_floors)
            for j in range(num_floors)
            if abs(i - j) > 1
        )
        self._pred_cache = {}
        self._succ_cache = {}

    def get_predecessors(self, j):
        """
        Returns the set of valid predecessor states N(j) for state j (1-indexed).
        N(j) = { i in S : A[i-1][j-1] > 0 }.
        For a banded A only i in {j-1, j, j+1} can qualify, so only those are scanned
        (|N(j)| <= 3); for a general A all F states are scanned (|N(j)| <= F).
        """
        if j not in self._pred_cache:
            if self.is_banded:
                candidates = [i for i in (j - 1, j, j + 1) if 1 <= i <= self.num_floors]
            else:
                candidates = range(1, self.num_floors + 1)
            self._pred_cache[j] = [i for i in candidates if self.A[i - 1][j - 1] > 0.0]
        return self._pred_cache[j]

    def get_successors(self, i):
        """Returns { j in S : A[i-1][j-1] > 0 } (1-indexed), banded-aware like get_predecessors."""
        if i not in self._succ_cache:
            if self.is_banded:
                candidates = [j for j in (i - 1, i, i + 1) if 1 <= j <= self.num_floors]
            else:
                candidates = range(1, self.num_floors + 1)
            self._succ_cache[i] = [j for j in candidates if self.A[i - 1][j - 1] > 0.0]
        return self._succ_cache[i]


def with_precomputed_emissions(hmm, observations):
    """
    Evaluates every b_j(o_t) once and returns (hmm2, keys) where hmm2 looks emissions up
    from that table and keys = [0, ..., T-1] stands in for the observations.
    Decoding (hmm2, keys) gives exactly the same result as decoding (hmm, observations);
    it lets several decoders share one emission pass, and lets the benchmark time the
    dynamic program separately from emission evaluation.
    """
    F = hmm.num_floors
    table = [[hmm.emission_fn(j, o) for j in range(1, F + 1)] for o in observations]
    hmm2 = HMM(F, hmm.pi, hmm.A, lambda state, t: table[t][state - 1])
    return hmm2, list(range(len(observations)))


def viterbi_decode(hmm, observations, dense=False, stats=None):
    """
    Finds the most likely sequence of floors (1-indexed) given the observations.
    Implements Viterbi Decoding in log-space for numerical stability.

    - dense=True ignores the predecessor sets and scans all F states at every step
      (textbook O(T F^2) Viterbi). Used to measure what the banded structure saves.
    - stats: optional dict; receives 'emission_evals' and 'transition_checks' counts.
    
    Returns:
    - path (list): The sequence of floors (1-indexed)
    - delta_table (list of dicts): The delta values (log-probabilities) for each timestep
    - psi_table (list of dicts): The backpointers for each timestep
    """
    T = len(observations)
    if T == 0:
        return [], [], []
    
    F = hmm.num_floors
    all_states = list(range(1, F + 1))
    preds = {j: (all_states if dense else hmm.get_predecessors(j)) for j in all_states}
    
    # delta[t][j] will store log-probability of reaching state j at timestep t (1-indexed)
    delta = [{} for _ in range(T + 1)]
    # psi[t][j] will store predecessor state index (1-indexed)
    psi = [{} for _ in range(T + 1)]
    
    # Step 1: Initialization (t = 1)
    o_1 = observations[0]
    for j in range(1, F + 1):
        b_val = hmm.emission_fn(j, o_1)
        _count(stats, "emission_evals")
        pi_val = hmm.pi[j - 1]
        delta[1][j] = safe_log(pi_val) + safe_log(b_val)
        psi[1][j] = None
        
    # Step 2: Recursion (t = 2 to T)
    for t in range(2, T + 1):
        o_t = observations[t - 1]
        for j in range(1, F + 1):
            N_j = preds[j]
            
            # Find max and argmax over i in N(j)
            max_val = float('-inf')
            best_i = None
            
            for i in N_j:
                log_trans = safe_log(hmm.A[i - 1][j - 1])
                val = delta[t - 1][i] + log_trans
                if val > max_val:
                    max_val = val
                    best_i = i
            _count(stats, "transition_checks", len(N_j))
            
            # If no valid predecessor (all had log probability -inf), fall back to j or first in N(j)
            if best_i is None:
                if N_j:
                    best_i = N_j[0]
                else:
                    best_i = j
            
            b_val = hmm.emission_fn(j, o_t)
            _count(stats, "emission_evals")
            delta[t][j] = max_val + safe_log(b_val)
            psi[t][j] = best_i
            
    # Step 3: Termination
    max_final_val = float('-inf')
    q_star_T = None
    for j in range(1, F + 1):
        if delta[T][j] > max_final_val:
            max_final_val = delta[T][j]
            q_star_T = j
            
    # Fallback if all paths have -inf probability
    if q_star_T is None:
        q_star_T = 1
        
    # Step 4: Backtracking
    q_star = [0] * (T + 1)
    q_star[T] = q_star_T
    
    for t in range(T - 1, 0, -1):
        q_star[t] = psi[t + 1][q_star[t + 1]]
        
    # Return 1-based path from t=1 to T (so we slice from 1)
    return q_star[1:], delta[1:], psi[1:]

def naive_snap(hmm, observations, stats=None):
    """
    Baseline Algorithm: Naive Snap-to-Nearest-Floor.
    For each timestep independently, picks the floor j with the highest emission likelihood b_j(o_t).
    
    Returns:
    - path (list): The sequence of floors (1-indexed)
    """
    path = []
    F = hmm.num_floors
    for o_t in observations:
        best_j = None
        max_b = float('-inf')
        for j in range(1, F + 1):
            b_val = hmm.emission_fn(j, o_t)
            _count(stats, "emission_evals")
            if b_val > max_b:
                max_b = b_val
                best_j = j
        # Fallback if all are 0 or -inf
        if best_j is None:
            best_j = 1
        path.append(best_j)
    return path


def greedy_constrained(hmm, observations, stats=None):
    """
    Middle baseline: online greedy tracking with the transition model but no lookahead.
    q_1 = argmax_j pi_j b_j(o_1); then q_t = argmax_{j : A[q_{t-1}][j] > 0} A[q_{t-1}][j] b_j(o_t).
    Uses the same pi, A and emissions as Viterbi, but commits to each floor immediately,
    so it can never revise an early mistake. Always physically valid for banded A.

    Returns:
    - path (list): The sequence of floors (1-indexed)
    """
    path = []
    prev = None
    for o_t in observations:
        if prev is None:
            candidates = [(j, safe_log(hmm.pi[j - 1])) for j in range(1, hmm.num_floors + 1)]
        else:
            candidates = [(j, safe_log(hmm.A[prev - 1][j - 1])) for j in hmm.get_successors(prev)]
        best_j = None
        best_val = float('-inf')
        for j, log_prior in candidates:
            val = log_prior + safe_log(hmm.emission_fn(j, o_t))
            _count(stats, "emission_evals")
            if val > best_val:
                best_val = val
                best_j = j
        # Fallback if every candidate is impossible: stay put (or floor 1 at t = 1)
        if best_j is None:
            best_j = prev if prev is not None else 1
        path.append(best_j)
        prev = best_j
    return path


def posterior_marginals(hmm, observations):
    """
    Forward-backward with per-step scaling. Returns gamma where gamma[t][j-1] = P(q_t = j | o_{1:T})
    (t is 0-indexed). Scaling keeps alpha/beta in [0, 1] so long trips do not underflow.
    """
    T = len(observations)
    F = hmm.num_floors
    if T == 0:
        return []
    E = [[hmm.emission_fn(j, o) for j in range(1, F + 1)] for o in observations]

    alpha = [[0.0] * F for _ in range(T)]
    scale = [1.0] * T
    for j in range(F):
        alpha[0][j] = hmm.pi[j] * E[0][j]
    for t in range(T):
        if t > 0:
            for j in range(1, F + 1):
                s = sum(alpha[t - 1][i - 1] * hmm.A[i - 1][j - 1] for i in hmm.get_predecessors(j))
                alpha[t][j - 1] = s * E[t][j - 1]
        c = sum(alpha[t])
        if c <= 0.0:
            # Observation impossible under every state: carry no information this step
            alpha[t] = [1.0 / F] * F
        else:
            scale[t] = c
            alpha[t] = [a / c for a in alpha[t]]

    beta = [[1.0] * F for _ in range(T)]
    for t in range(T - 2, -1, -1):
        for i in range(1, F + 1):
            beta[t][i - 1] = sum(
                hmm.A[i - 1][j - 1] * E[t + 1][j - 1] * beta[t + 1][j - 1]
                for j in hmm.get_successors(i)
            ) / scale[t + 1]

    gamma = []
    for t in range(T):
        g = [alpha[t][j] * beta[t][j] for j in range(F)]
        z = sum(g)
        gamma.append([x / z for x in g] if z > 0.0 else [1.0 / F] * F)
    return gamma


def posterior_decode(hmm, observations):
    """
    Max-marginal (posterior) decoding: q_t = argmax_j P(q_t = j | o_{1:T}) for each t separately.
    This maximizes the expected number of correct timesteps, whereas Viterbi maximizes the
    probability of the whole path — so it can score higher on timestep accuracy but may
    return a path containing transitions that A forbids.

    Returns:
    - path (list): The sequence of floors (1-indexed)
    """
    gamma = posterior_marginals(hmm, observations)
    return [max(range(len(g)), key=lambda j: g[j]) + 1 for g in gamma]

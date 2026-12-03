import math

from hmm_model import HMM, naive_snap, viterbi_decode

HAND_WORKED_OBS = ["Low", "High", "Mid"]
EXPECTED_VITERBI = [1, 2, 2]
EXPECTED_NAIVE = [1, 3, 2]
EXPECTED_DELTAS = [
    {1: 0.420000, 2: 0.060000, 3: 0.010000},
    {1: 0.033600, 2: 0.016800, 3: 0.007200},
    {1: 0.005376, 2: 0.007056, 3: 0.001512},
]


def build_hand_worked_hmm():
    """Discrete 3-floor HMM from the hand-worked example."""
    num_floors = 3
    pi = [0.6, 0.3, 0.1]
    A = [
        [0.8, 0.2, 0.0],
        [0.1, 0.7, 0.2],
        [0.0, 0.3, 0.7],
    ]
    B = [
        [0.7, 0.2, 0.1],
        [0.2, 0.6, 0.2],
        [0.1, 0.3, 0.6],
    ]
    symbol_map = {"Low": 0, "Mid": 1, "High": 2}

    def discrete_emission_fn(state, obs):
        return B[state - 1][symbol_map[obs]]

    return HMM(num_floors, pi, A, discrete_emission_fn)


def verify_hand_worked_example():
    """
    Run hand-worked decode and assert paths/trellis match theory.
    Returns result dict for tests and reporting.
    """
    hmm = build_hand_worked_hmm()
    viterbi_path, delta_table, psi_table = viterbi_decode(hmm, HAND_WORKED_OBS)
    naive_path = naive_snap(hmm, HAND_WORKED_OBS)

    assert viterbi_path == EXPECTED_VITERBI
    assert naive_path == EXPECTED_NAIVE

    for t in range(len(HAND_WORKED_OBS)):
        for floor in range(1, 4):
            actual_p = math.exp(delta_table[t][floor])
            expected_p = EXPECTED_DELTAS[t][floor]
            assert abs(actual_p - expected_p) < 1e-6

    return {
        "observations": list(HAND_WORKED_OBS),
        "viterbi_path": viterbi_path,
        "naive_path": naive_path,
        "delta_table": delta_table,
        "psi_table": psi_table,
    }


def run_hand_worked_example():
    """Prints the hand-worked example verification (also used from main.py)."""
    print("=" * 60)
    print("RUNNING HAND-WORKED EXAMPLE VERIFICATION")
    print("=" * 60)

    result = verify_hand_worked_example()
    observations = result["observations"]
    viterbi_path = result["viterbi_path"]
    naive_path = result["naive_path"]
    delta_table = result["delta_table"]
    psi_table = result["psi_table"]

    print(f"Observation sequence: {observations}")
    print(f"Viterbi decoded path: {viterbi_path}")
    print(f"Naive baseline path:  {naive_path}")

    print("\nTreillis delta values (converted back from log-space):")
    for t in range(len(observations)):
        print(f"Timestep {t+1} (obs: {observations[t]}):")
        for floor in range(1, 4):
            log_prob = delta_table[t][floor]
            raw_prob = math.exp(log_prob)
            psi_val = psi_table[t][floor]
            print(f"  Floor {floor}: Probability = {raw_prob:.6f} | Predecessor = {psi_val}")

    print("\n>>> SUCCESS: Hand-worked example matches theoretical values exactly!")
    print("Viterbi path is physically consistent (all transitions <= 1).")
    print(
        f"Naive Baseline contains an IMPOSSIBLE transition from floor 1 to floor 3 "
        f"(transition = {abs(naive_path[1] - naive_path[0])})."
    )
    print("=" * 60 + "\n")

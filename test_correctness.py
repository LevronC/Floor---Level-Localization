"""
Exhaustive correctness checks: compare decoders against brute force over all F^T paths
on many small random HMMs (banded and dense), not just one hand-picked example.
"""

import itertools
import math
import random
import unittest

from hand_worked_example import build_hand_worked_hmm, HAND_WORKED_OBS
from hmm_model import (
    HMM,
    greedy_constrained,
    naive_snap,
    posterior_decode,
    posterior_marginals,
    safe_log,
    viterbi_decode,
    with_precomputed_emissions,
)
from simulation import GarageSimulator, is_sequence_physically_valid

NUM_RANDOM_CASES = 200


def path_log_score(hmm, observations, path):
    """log P(path, observations) computed directly from the HMM definition."""
    s = safe_log(hmm.pi[path[0] - 1]) + safe_log(hmm.emission_fn(path[0], observations[0]))
    for t in range(1, len(observations)):
        s += safe_log(hmm.A[path[t - 1] - 1][path[t] - 1])
        s += safe_log(hmm.emission_fn(path[t], observations[t]))
    return s


def brute_force_best_score(hmm, observations):
    F, T = hmm.num_floors, len(observations)
    return max(
        path_log_score(hmm, observations, list(p))
        for p in itertools.product(range(1, F + 1), repeat=T)
    )


def brute_force_marginals(hmm, observations):
    F, T = hmm.num_floors, len(observations)
    totals = [[0.0] * F for _ in range(T)]
    z = 0.0
    for p in itertools.product(range(1, F + 1), repeat=T):
        w = math.exp(path_log_score(hmm, observations, list(p)))
        z += w
        for t, j in enumerate(p):
            totals[t][j - 1] += w
    return [[x / z for x in row] for row in totals]


def _normalize(row):
    s = sum(row)
    return [x / s for x in row]


def random_discrete_hmm(rng, F, banded, num_symbols=3):
    A = []
    for i in range(F):
        row = [rng.random() if (not banded or abs(i - j) <= 1) else 0.0 for j in range(F)]
        A.append(_normalize(row))
    pi = _normalize([rng.random() for _ in range(F)])
    B = [_normalize([rng.random() for _ in range(num_symbols)]) for _ in range(F)]
    return HMM(F, pi, A, lambda state, o: B[state - 1][o])


class TestViterbiExactness(unittest.TestCase):
    def _check_random_cases(self, banded, dense):
        rng = random.Random(2026 + banded * 10 + dense)
        for case in range(NUM_RANDOM_CASES):
            F = rng.randint(2, 4)
            T = rng.randint(1, 6)
            hmm = random_discrete_hmm(rng, F, banded)
            obs = [rng.randrange(3) for _ in range(T)]
            path, _, _ = viterbi_decode(hmm, obs, dense=dense)
            self.assertEqual(len(path), T)
            self.assertAlmostEqual(
                path_log_score(hmm, obs, path),
                brute_force_best_score(hmm, obs),
                places=9,
                msg=f"case {case}: F={F} T={T} banded={banded} dense={dense}",
            )

    def test_banded_matches_brute_force(self):
        self._check_random_cases(banded=True, dense=False)

    def test_dense_A_matches_brute_force(self):
        # Regression: a non-banded A must not be restricted to {j-1, j, j+1}.
        self._check_random_cases(banded=False, dense=False)

    def test_dense_mode_matches_brute_force(self):
        self._check_random_cases(banded=True, dense=True)
        self._check_random_cases(banded=False, dense=True)

    def test_banded_detection(self):
        rng = random.Random(1)
        self.assertTrue(random_discrete_hmm(rng, 5, banded=True).is_banded)
        self.assertFalse(random_discrete_hmm(rng, 5, banded=False).is_banded)
        self.assertTrue(GarageSimulator(8).create_hmm_model().is_banded)

    def test_non_banded_predecessors_include_far_floors(self):
        A = [[0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]]
        hmm = HMM(3, [1 / 3] * 3, A, lambda s, o: 1.0)
        self.assertEqual(set(hmm.get_predecessors(1)), {1, 3})
        self.assertEqual(set(hmm.get_successors(1)), {1, 3})


class TestOperationCounts(unittest.TestCase):
    def test_banded_vs_dense_transition_checks(self):
        for F in (3, 8, 20):
            T = 30
            sim = GarageSimulator(num_floors=F)
            random.seed(F)
            _, obs = sim.generate_trip(T)
            hmm = sim.create_hmm_model()
            banded, dense = {}, {}
            p1, _, _ = viterbi_decode(hmm, obs, stats=banded)
            p2, _, _ = viterbi_decode(hmm, obs, dense=True, stats=dense)
            self.assertEqual(p1, p2)
            # Emissions: exactly T*F either way
            self.assertEqual(banded["emission_evals"], T * F)
            self.assertEqual(dense["emission_evals"], T * F)
            # Transitions: sum_j |N(j)| = 3F - 2 per step (banded) vs F^2 (dense)
            self.assertEqual(banded["transition_checks"], (T - 1) * (3 * F - 2))
            self.assertEqual(dense["transition_checks"], (T - 1) * F * F)

    def test_naive_emission_count(self):
        hmm = build_hand_worked_hmm()
        stats = {}
        naive_snap(hmm, HAND_WORKED_OBS, stats=stats)
        self.assertEqual(stats["emission_evals"], 3 * len(HAND_WORKED_OBS))


class TestPosteriorDecoding(unittest.TestCase):
    def test_marginals_match_brute_force(self):
        rng = random.Random(7)
        for _ in range(100):
            F = rng.randint(2, 4)
            T = rng.randint(1, 5)
            hmm = random_discrete_hmm(rng, F, banded=rng.random() < 0.5)
            obs = [rng.randrange(3) for _ in range(T)]
            got = posterior_marginals(hmm, obs)
            want = brute_force_marginals(hmm, obs)
            for t in range(T):
                self.assertAlmostEqual(sum(got[t]), 1.0, places=9)
                for j in range(F):
                    self.assertAlmostEqual(got[t][j], want[t][j], places=9)

    def test_long_trip_does_not_underflow(self):
        random.seed(3)
        sim = GarageSimulator(num_floors=8)
        true_path, obs = sim.generate_trip(2000, noise_level="high")
        gamma = posterior_marginals(sim.create_hmm_model("high"), obs)
        self.assertTrue(all(abs(sum(g) - 1.0) < 1e-9 for g in gamma))
        self.assertEqual(len(posterior_decode(sim.create_hmm_model("high"), obs)), len(true_path))

    def test_hand_worked_posterior(self):
        hmm = build_hand_worked_hmm()
        got = posterior_marginals(hmm, HAND_WORKED_OBS)
        want = brute_force_marginals(hmm, HAND_WORKED_OBS)
        self.assertEqual(
            posterior_decode(hmm, HAND_WORKED_OBS),
            [max(range(3), key=lambda j: row[j]) + 1 for row in want],
        )
        for t in range(3):
            for j in range(3):
                self.assertAlmostEqual(got[t][j], want[t][j], places=12)


class TestGreedyBaseline(unittest.TestCase):
    def test_hand_worked_greedy_commits_early(self):
        # t1: argmax pi*b(Low) = floor 1; t2 from 1: 0.8*0.1 > 0.2*0.2 -> 1;
        # t3 from 1: 0.8*0.2 > 0.2*0.6 -> 1. Viterbi revises to [1, 2, 2]; greedy cannot.
        self.assertEqual(greedy_constrained(build_hand_worked_hmm(), HAND_WORKED_OBS), [1, 1, 1])

    def test_greedy_always_valid_on_simulated_trips(self):
        for seed in range(20):
            random.seed(seed)
            sim = GarageSimulator(num_floors=5)
            _, obs = sim.generate_trip(60, noise_level="high")
            path = greedy_constrained(sim.create_hmm_model("high"), obs)
            self.assertEqual(len(path), 60)
            self.assertTrue(is_sequence_physically_valid(path))

    def test_greedy_never_beats_viterbi_path_score(self):
        rng = random.Random(11)
        for _ in range(100):
            hmm = random_discrete_hmm(rng, rng.randint(2, 5), banded=True)
            obs = [rng.randrange(3) for _ in range(rng.randint(1, 8))]
            v, _, _ = viterbi_decode(hmm, obs)
            g = greedy_constrained(hmm, obs)
            self.assertGreaterEqual(
                path_log_score(hmm, obs, v) + 1e-12, path_log_score(hmm, obs, g)
            )


class TestPrecomputedEmissions(unittest.TestCase):
    def test_same_results_as_direct_decoding(self):
        for seed in range(10):
            random.seed(seed)
            sim = GarageSimulator(num_floors=5)
            _, obs = sim.generate_trip(40, gps_dropout_prob=0.3, noise_level="high")
            hmm = sim.create_hmm_model("high")
            hmm2, keys = with_precomputed_emissions(hmm, obs)
            self.assertEqual(viterbi_decode(hmm, obs)[0], viterbi_decode(hmm2, keys)[0])
            self.assertEqual(naive_snap(hmm, obs), naive_snap(hmm2, keys))
            self.assertEqual(greedy_constrained(hmm, obs), greedy_constrained(hmm2, keys))
            self.assertEqual(posterior_decode(hmm, obs), posterior_decode(hmm2, keys))


if __name__ == "__main__":
    unittest.main()

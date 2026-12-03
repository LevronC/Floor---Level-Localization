"""
Edge cases of the decoders, as defined in docs/FINAL_REPORT.md (Sections 1.4 and 5.2):
empty input, floors with no legal predecessor, inputs where every path has probability 0,
the two-row delta variant, and log-space emissions that must not underflow.
"""
import itertools
import math
import random
import unittest

from hmm_model import (
    HMM,
    NoFeasiblePathError,
    greedy_constrained,
    naive_snap,
    posterior_decode,
    safe_log,
    truncated_normal_pdf,
    viterbi_decode,
)
from simulation import GarageSimulator, is_sequence_physically_valid
from sim_config import GPS_BOUNDS, PRESSURE_BOUNDS, TURNS_BOUNDS, get_noise_sigmas


def path_log_score(hmm, obs, path):
    s = safe_log(hmm.pi[path[0] - 1]) + hmm.log_b(path[0], obs[0])
    for t in range(1, len(obs)):
        s += safe_log(hmm.A[path[t - 1] - 1][path[t] - 1]) + hmm.log_b(path[t], obs[t])
    return s


def brute_force_best(hmm, obs):
    F = hmm.num_floors
    return max(path_log_score(hmm, obs, list(p)) for p in itertools.product(range(1, F + 1), repeat=len(obs)))


def discrete_hmm(pi, A, B):
    return HMM(len(pi), pi, A, lambda state, o: B[state - 1][o])


class TestEmptyObservations(unittest.TestCase):
    def test_every_decoder_returns_an_empty_path(self):
        hmm = discrete_hmm([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [[0.7, 0.3], [0.2, 0.8]])
        self.assertEqual(viterbi_decode(hmm, []), ([], [], []))
        self.assertEqual(naive_snap(hmm, []), [])
        self.assertEqual(greedy_constrained(hmm, []), [])
        self.assertEqual(posterior_decode(hmm, []), [])


class TestNoLegalPredecessor(unittest.TestCase):
    def test_unreachable_floor_gets_nil_backpointer(self):
        # Nothing can enter floor 3 (column 3 of A is zero) and pi_3 = 0.
        A = [[0.8, 0.2, 0.0], [0.3, 0.7, 0.0], [0.0, 0.5, 0.5]]
        hmm = discrete_hmm([0.6, 0.4, 0.0], A, [[0.6, 0.4], [0.3, 0.7], [0.1, 0.9]])
        obs = [0, 1, 1, 0]
        path, delta, psi = viterbi_decode(hmm, obs)
        self.assertTrue(all(math.isinf(delta[t][3]) and delta[t][3] < 0 for t in range(len(obs))))
        self.assertTrue(all(psi[t][3] is None for t in range(1, len(obs))))
        self.assertNotIn(3, path)
        self.assertAlmostEqual(path_log_score(hmm, obs, path), brute_force_best(hmm, obs), places=12)


class TestEveryPathImpossible(unittest.TestCase):
    def test_reading_impossible_on_every_floor_raises(self):
        B = [[0.5, 0.5, 0.0], [0.4, 0.6, 0.0]]  # symbol 2 cannot be emitted anywhere
        hmm = discrete_hmm([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], B)
        with self.assertRaises(NoFeasiblePathError):
            viterbi_decode(hmm, [0, 2, 1])

    def test_transitions_rule_out_every_path_raises(self):
        # Start on floor 1, never leave it, but the second reading is only possible on floor 2.
        hmm = discrete_hmm([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(NoFeasiblePathError):
            viterbi_decode(hmm, [0, 1])

    def test_sparse_models_match_brute_force_or_raise(self):
        rng = random.Random(311)
        raised = matched = 0
        for _ in range(300):
            F, T = rng.randint(2, 4), rng.randint(1, 6)
            A = []
            for i in range(F):
                row = [rng.random() if abs(i - j) <= 1 and rng.random() < 0.7 else 0.0 for j in range(F)]
                if sum(row) == 0.0:
                    row[i] = 1.0
                A.append([x / sum(row) for x in row])
            pi = [rng.random() if rng.random() < 0.6 else 0.0 for _ in range(F)]
            if sum(pi) == 0.0:
                pi[0] = 1.0
            pi = [x / sum(pi) for x in pi]
            B = [[rng.random() if rng.random() < 0.6 else 0.0 for _ in range(3)] for _ in range(F)]
            hmm = discrete_hmm(pi, A, B)
            obs = [rng.randrange(3) for _ in range(T)]
            best = brute_force_best(hmm, obs)
            if best == float("-inf"):
                with self.assertRaises(NoFeasiblePathError):
                    viterbi_decode(hmm, obs)
                raised += 1
            else:
                path, _, _ = viterbi_decode(hmm, obs)
                self.assertAlmostEqual(path_log_score(hmm, obs, path), best, places=9)
                matched += 1
        self.assertGreater(raised, 0)
        self.assertGreater(matched, 0)


class TestTwoRowDelta(unittest.TestCase):
    def test_two_rows_give_the_same_path_and_backpointers(self):
        rng = random.Random(7)
        for _ in range(200):
            F, T = rng.randint(2, 6), rng.randint(1, 30)
            A = [[rng.random() if abs(i - j) <= 1 else 0.0 for j in range(F)] for i in range(F)]
            A = [[x / sum(r) for x in r] for r in A]
            pi = [1.0 / F] * F
            B = [[rng.random() for _ in range(3)] for _ in range(F)]
            hmm = discrete_hmm(pi, A, B)
            obs = [rng.randrange(3) for _ in range(T)]
            full = viterbi_decode(hmm, obs)
            lean = viterbi_decode(hmm, obs, keep_delta=False)
            self.assertEqual(full[0], lean[0])
            self.assertEqual(full[2], lean[2])
            self.assertIsNone(lean[1])

    def test_two_rows_on_simulated_trips(self):
        for seed in range(5):
            random.seed(seed)
            sim = GarageSimulator(num_floors=8)
            _, obs = sim.generate_trip(200, gps_dropout_prob=0.3, noise_level="high")
            hmm = sim.create_hmm_model("high")
            self.assertEqual(viterbi_decode(hmm, obs)[0], viterbi_decode(hmm, obs, keep_delta=False)[0])


class TestLogSpaceEmissions(unittest.TestCase):
    # A reading from the model-mismatch experiment (true noise high, decoder assumes low):
    # 2.03 hPa below the roof mean is z = 40.6 at sigma_P = 0.05, where exp(-z^2/2) underflows.
    FAR_READING = (1009.778, 0.12, 0.782, False)

    def _linear_hmm(self, sim, noise):
        sP, sG, sC = get_noise_sigmas(noise)

        def b(state, obs):
            p, g, c, drop = obs
            prm = sim.floor_params[state]
            g_lik = 1.0 if drop or g == 0.0 else truncated_normal_pdf(g, prm["gps_mean"], sG, *GPS_BOUNDS)
            return (truncated_normal_pdf(p, prm["pressure_mean"], sP, *PRESSURE_BOUNDS) * g_lik
                    * truncated_normal_pdf(c, prm["turns_mean"], sC, *TURNS_BOUNDS))

        return HMM(sim.num_floors, sim.pi, sim.A, b)

    def test_far_reading_stays_finite(self):
        sim = GarageSimulator(num_floors=5)
        log_hmm = sim.create_hmm_model("low")
        lin_hmm = self._linear_hmm(sim, "low")
        self.assertTrue(all(lin_hmm.emission_fn(j, self.FAR_READING) == 0.0 for j in range(1, 6)))
        self.assertTrue(all(math.isfinite(log_hmm.log_b(j, self.FAR_READING)) for j in range(1, 6)))
        path, _, _ = viterbi_decode(log_hmm, [self.FAR_READING] * 3)
        self.assertTrue(is_sequence_physically_valid(path))

    def test_log_and_linear_emissions_agree_on_ordinary_trips(self):
        for seed in range(10):
            random.seed(seed)
            sim = GarageSimulator(num_floors=5)
            _, obs = sim.generate_trip(80, gps_dropout_prob=0.3, noise_level="high")
            log_hmm, lin_hmm = sim.create_hmm_model("high"), self._linear_hmm(sim, "high")
            self.assertEqual(viterbi_decode(log_hmm, obs)[0], viterbi_decode(lin_hmm, obs)[0])
            self.assertEqual(naive_snap(log_hmm, obs), naive_snap(lin_hmm, obs))
            self.assertEqual(posterior_decode(log_hmm, obs), posterior_decode(lin_hmm, obs))


class TestMapVersusPerStep(unittest.TestCase):
    def test_three_objectives_give_three_answers(self):
        # Hand-worked model, readings High, Low, High (report Table 6):
        # MAP path, per-step posterior (MPM) and per-step likelihood all differ, and the two
        # per-step answers jump from floor 1 to floor 3, which A forbids.
        from hand_worked_example import build_hand_worked_hmm
        hmm = build_hand_worked_hmm()
        obs = ["High", "Low", "High"]
        self.assertEqual(viterbi_decode(hmm, obs)[0], [1, 1, 1])
        self.assertEqual(posterior_decode(hmm, obs), [1, 1, 3])
        self.assertEqual(naive_snap(hmm, obs), [3, 1, 3])
        self.assertFalse(is_sequence_physically_valid([1, 1, 3]))


class TestPredecessorStorage(unittest.TestCase):
    def test_stored_predecessor_entries(self):
        for F in (3, 8, 20):
            banded = [[0.5 if abs(i - j) <= 1 else 0.0 for j in range(F)] for i in range(F)]
            dense = [[1.0 / F] * F for _ in range(F)]
            hb = HMM(F, [1.0 / F] * F, banded, lambda s, o: 1.0)
            hd = HMM(F, [1.0 / F] * F, dense, lambda s, o: 1.0)
            self.assertEqual(sum(len(hb.get_predecessors(j)) for j in range(1, F + 1)), 3 * F - 2)
            self.assertEqual(sum(len(hd.get_predecessors(j)) for j in range(1, F + 1)), F * F)


if __name__ == "__main__":
    unittest.main()

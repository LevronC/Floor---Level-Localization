import unittest

from hmm_model import naive_snap, viterbi_decode
from sim_rng import seed_sweep_trial
from simulation import GarageSimulator, calculate_metrics, is_sequence_physically_valid


class TestEndToEndPipeline(unittest.TestCase):
    def test_viterbi_produces_valid_path_on_sim_trip(self):
        seed_sweep_trial(99, cell_index=0, trial_index=0)
        sim = GarageSimulator(num_floors=5)
        hmm = sim.create_hmm_model(noise_level="medium")
        true_path, observations = sim.generate_trip(
            40, gps_dropout_prob=0.3, noise_level="medium", gps_dropout_duration=3
        )
        v_path, _, _ = viterbi_decode(hmm, observations)
        n_path = naive_snap(hmm, observations)

        self.assertEqual(len(v_path), len(true_path))
        self.assertTrue(is_sequence_physically_valid(v_path))

        v_acc, _, v_valid = calculate_metrics(true_path, v_path)
        n_acc, _, n_valid = calculate_metrics(true_path, n_path)
        self.assertEqual(v_valid, 1.0)
        self.assertGreaterEqual(v_acc, 0.0)
        self.assertLessEqual(v_acc, 1.0)
        self.assertGreaterEqual(n_acc, 0.0)
        self.assertLessEqual(n_acc, 1.0)

    def test_seeded_sweep_cell_is_repeatable(self):
        seed_sweep_trial(42, 10, 2)
        sim = GarageSimulator(num_floors=3)
        p1, o1 = sim.generate_trip(15, gps_dropout_prob=0.2, gps_dropout_duration=5)
        seed_sweep_trial(42, 10, 2)
        sim = GarageSimulator(num_floors=3)
        p2, o2 = sim.generate_trip(15, gps_dropout_prob=0.2, gps_dropout_duration=5)
        self.assertEqual(p1, p2)
        self.assertEqual(o1, o2)


if __name__ == "__main__":
    unittest.main()

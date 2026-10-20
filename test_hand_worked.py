import math
import unittest

from hand_worked_example import (
    EXPECTED_DELTAS,
    EXPECTED_NAIVE,
    EXPECTED_VITERBI,
    HAND_WORKED_OBS,
    verify_hand_worked_example,
)
from simulation import is_sequence_physically_valid


class TestHandWorkedExample(unittest.TestCase):
    def test_paths_and_trellis(self):
        result = verify_hand_worked_example()
        self.assertEqual(result["viterbi_path"], EXPECTED_VITERBI)
        self.assertEqual(result["naive_path"], EXPECTED_NAIVE)
        for t in range(len(HAND_WORKED_OBS)):
            for floor in range(1, 4):
                p = math.exp(result["delta_table"][t][floor])
                self.assertAlmostEqual(p, EXPECTED_DELTAS[t][floor], places=5)

    def test_viterbi_valid_naive_invalid(self):
        result = verify_hand_worked_example()
        self.assertTrue(is_sequence_physically_valid(result["viterbi_path"]))
        self.assertFalse(is_sequence_physically_valid(result["naive_path"]))


if __name__ == "__main__":
    unittest.main()

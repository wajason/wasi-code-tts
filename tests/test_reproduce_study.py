"""Verifies every headline number in the 129-problem empirical study against frozen JSON."""
import unittest

import reproduce


class TestReproduceStudy(unittest.TestCase):
    def test_all_study_metrics_verified(self):
        data = reproduce.load_study()
        stats = reproduce.verify_study(data)
        self.assertGreater(stats["sft_dev31_illusion_gain"], 9.0)
        self.assertLess(stats["sft_cv129_actual_drop"], -6.0)
        self.assertAlmostEqual(stats["final_acc_n16_judge"], 80.62, places=2)


if __name__ == "__main__":
    unittest.main()

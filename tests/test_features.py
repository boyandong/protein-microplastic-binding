import unittest

from psbinder.features import mean_hydropathy, net_charge, theoretical_pi, transmembrane_like


class FeatureTests(unittest.TestCase):
    def test_basic_sequence_is_positive(self):
        self.assertGreater(net_charge("KKKKRRRR", 7.0), 0)

    def test_acidic_sequence_is_negative(self):
        self.assertLess(net_charge("DDDDEEEE", 7.0), 0)

    def test_pi_order(self):
        self.assertGreater(theoretical_pi("KKKKRRRR"), theoretical_pi("DDDDEEEE"))

    def test_hydropathy_order(self):
        self.assertGreater(mean_hydropathy("AVILMF"), mean_hydropathy("DEKRQN"))

    def test_transmembrane_flag(self):
        self.assertTrue(transmembrane_like("M" + "AILMFWV" * 3))
        self.assertFalse(transmembrane_like("DEKRQN" * 4))


if __name__ == "__main__":
    unittest.main()


import unittest

from experiments.repro_compare import nested_frontier


class NestedFrontierTest(unittest.TestCase):
    """The reproducibility protocol's frontier exception applied to arms nested in R3 memory-capped cells."""

    def test_killed_at_cap_in_reference_run_may_flip(self):
        self.assertTrue(nested_frontier('R3-2000000-B-cap128', 'killed (SIGKILL: OOM or cap)', None))

    def test_reference_peak_within_five_percent_of_cap(self):
        self.assertTrue(nested_frontier('R3-5000000-B-cap256', 'ok/ok', 250.0))
        self.assertFalse(nested_frontier('R3-5000000-B-cap256', 'ok/ok', 200.0))

    def test_uncapped_cells_never_qualify(self):
        self.assertFalse(nested_frontier('R12-5000000-B', 'killed (SIGKILL: OOM or cap)', None))
        self.assertFalse(nested_frontier('R12-5000000-B', 'ok/ok', 1.0e9))


if __name__ == '__main__':
    unittest.main()

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

# data-cleaning/ has a hyphen, so load the script by path instead of importing a package.
_PATH = Path(__file__).resolve().parents[1] / "data-cleaning" / "clean_data.py"
_SPEC = importlib.util.spec_from_file_location("clean_data", _PATH)
clean_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(clean_data)


def _flows(**overrides):
    base = {
        "Fwd Header Length": [40.0] * 6,
        "Bwd Header Length": [40.0] * 6,
        "min_seg_size_forward": [20.0] * 6,
        "Flow IAT Min": [5.0] * 6,
        "Init_Win_bytes_forward": [-1.0] * 6,
        "Init_Win_bytes_backward": [-1.0] * 6,
    }
    base.update(overrides)
    return pd.DataFrame(base)


class FixExtractorErrorsTest(unittest.TestCase):
    def test_clean_rows_are_unchanged(self):
        df = _flows()
        fixed, dropped, clamped = clean_data.fix_extractor_errors(df)
        pd.testing.assert_frame_equal(fixed, df)
        self.assertEqual((dropped, clamped), (0, 0))

    def test_negative_gaps_are_clamped_to_zero(self):
        df = _flows(**{"Flow IAT Min": [-1.0, -43.0, 0.0, 7.0, 5.0, 5.0]})
        fixed, dropped, clamped = clean_data.fix_extractor_errors(df)
        self.assertEqual(fixed["Flow IAT Min"].tolist(), [0.0, 0.0, 0.0, 7.0, 5.0, 5.0])
        self.assertEqual((dropped, clamped), (0, 2))
        self.assertEqual(df["Flow IAT Min"].iloc[0], -1.0)  # input is not modified

    def test_overflowed_values_drop_the_row(self):
        df = _flows(**{
            "Fwd Header Length": [-1.0, -1.5e11, 40.0, 40.0, 40.0, 40.0],
            "Bwd Header Length": [40.0, 40.0, -2.2e11, 40.0, 40.0, 40.0],
            "min_seg_size_forward": [20.0, 20.0, 20.0, -1.4e9, -1.0, 20.0],
        })
        fixed, dropped, clamped = clean_data.fix_extractor_errors(df)
        self.assertEqual(fixed.index.tolist(), [4, 5])
        self.assertEqual((dropped, clamped), (4, 0))

    def test_not_applicable_markers_are_kept(self):
        df = _flows(**{"min_seg_size_forward": [-1.0] * 6})
        fixed, dropped, _ = clean_data.fix_extractor_errors(df)
        self.assertEqual(dropped, 0)
        self.assertTrue((fixed["min_seg_size_forward"] == -1).all())
        self.assertTrue((fixed["Init_Win_bytes_forward"] == -1).all())
        self.assertTrue((fixed["Init_Win_bytes_backward"] == -1).all())

    def test_row_both_dropped_and_clamped_counts_once(self):
        df = _flows(**{
            "Fwd Header Length": [-5.0, 40.0, 40.0, 40.0, 40.0, 40.0],
            "Flow IAT Min": [-2.0, -3.0, 5.0, 5.0, 5.0, 5.0],
        })
        fixed, dropped, clamped = clean_data.fix_extractor_errors(df)
        self.assertEqual(len(fixed), 5)
        self.assertEqual((dropped, clamped), (1, 1))


if __name__ == "__main__":
    unittest.main()

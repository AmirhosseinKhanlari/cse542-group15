import importlib.util
import unittest
from pathlib import Path

import pandas as pd

# data-cleaning/ has a hyphen, so load the script by path instead of importing a package.
_PATH = Path(__file__).resolve().parents[1] / "data-cleaning" / "v2" / "clean_data.py"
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


def _written(*times):
    """Times as written in the CSVs, parsed the way the script parses them."""
    return pd.to_datetime(pd.Series(times), format=clean_data.TIMESTAMP_FORMAT)


class TwelveHourClockTest(unittest.TestCase):
    def test_capture_without_wrap_is_unchanged(self):
        for times in [("16/06/2017 03:55:00", "16/06/2017 04:10:30", "16/06/2017 03:58:00"),
                      ("16/06/2017 11:50:00", "16/06/2017 12:05:00"),  # 11 AM -> noon
                      ("16/06/2017 12:01:00", "16/06/2017 12:40:00")]:
            ts = _written(*times)
            fixed, changed = clean_data.fix_12_hour_clock(ts)
            pd.testing.assert_series_equal(fixed, ts)
            self.assertEqual(changed, 0)

    def test_twelve_to_one_wrap_follows_twelve(self):
        ts = _written("13/06/2017 01:10:00", "13/06/2017 12:50:00", "13/06/2017 01:00:00")
        fixed, changed = clean_data.fix_12_hour_clock(ts)
        self.assertEqual(fixed.tolist(), list(pd.to_datetime(
            ["2017-06-13 13:10:00", "2017-06-13 12:50:00", "2017-06-13 13:00:00"])))
        self.assertEqual(changed, 2)

    def test_midnight_wrap_keeps_the_written_dates(self):
        # 11:50 PM on the 15th, then 12:10 AM and 12:30 AM on the 16th.
        ts = _written("15/06/2017 11:50:00", "16/06/2017 12:10:00", "16/06/2017 12:30:00")
        fixed, changed = clean_data.fix_12_hour_clock(ts)
        self.assertEqual(fixed.tolist(), list(pd.to_datetime(
            ["2017-06-15 23:50:00", "2017-06-16 00:10:00", "2017-06-16 00:30:00"])))
        self.assertEqual(changed, 3)
        self.assertTrue(fixed.is_monotonic_increasing)

    def test_resolution_index_and_empty_input(self):
        ts = _written("13/06/2017 12:59:59", "13/06/2017 01:00:01").set_axis([7, 3])
        fixed, _ = clean_data.fix_12_hour_clock(ts)
        self.assertEqual(fixed.index.tolist(), [7, 3])
        self.assertEqual(fixed.dtype, ts.dtype)
        self.assertEqual((fixed.iloc[1] - fixed.iloc[0]).total_seconds(), 2)
        empty, changed = clean_data.fix_12_hour_clock(ts.iloc[:0])
        self.assertEqual((len(empty), changed), (0, 0))


def _capture(*flows):
    """One app's rows as (minute, source IP, source port, destination port)."""
    start = pd.Timestamp("2017-06-13 10:00:00")
    return pd.DataFrame({
        "timestamp": [start + pd.Timedelta(minutes=m) for m, *_ in flows],
        "Source IP": [ip for _, ip, _, _ in flows],
        "Source Port": [sp for *_, sp, _ in flows],
        "Destination Port": [dp for *_, dp in flows],
    })


class RebootTest(unittest.TestCase):
    def test_request_from_unassigned_address_is_the_reboot(self):
        df = _capture((0, "10.42.0.151", 40000, 443), (23, "0.0.0.0", 68, 67),
                      (24, "10.42.0.151", 40001, 443))
        self.assertEqual(clean_data.reboot_time(df), df["timestamp"].iloc[1])

    def test_renewal_from_assigned_address_is_ignored(self):
        df = _capture((0, "10.42.0.151", 40000, 443), (6, "10.42.0.151", 68, 67))
        self.assertTrue(pd.isna(clean_data.reboot_time(df)))

    def test_request_at_capture_start_is_ignored(self):
        df = _capture((0, "10.42.0.151", 40000, 443), (0.5, "0.0.0.0", 68, 67),
                      (16.8, "0.0.0.0", 68, 67))
        self.assertEqual(clean_data.reboot_time(df), df["timestamp"].iloc[2])

    def test_no_dhcp_gives_nat(self):
        df = _capture((0, "10.42.0.151", 40000, 53), (5, "10.42.0.151", 40001, 443))
        self.assertTrue(pd.isna(clean_data.reboot_time(df)))

    def test_after_reboot_column(self):
        df = pd.DataFrame({
            "app_id": ["06_13_2017-ad-x-" + "a" * 32] * 3,
            "timestamp": pd.to_datetime(["2017-06-13 10:00", "2017-06-13 10:23", "2017-06-13 10:30"]),
            "Total Fwd Packets": [3.0] * 3,
            "Total Backward Packets": [3.0] * 3,
        })
        out = clean_data.add_evaluation_columns(df, df["timestamp"].iloc[1])
        self.assertEqual(out["after_reboot"].tolist(), [False, True, True])
        out = clean_data.add_evaluation_columns(df)
        self.assertEqual(out["after_reboot"].tolist(), [False, False, False])
        self.assertEqual(out["after_reboot"].dtype, bool)


class EvaluationColumnsTest(unittest.TestCase):
    def test_app_group_strips_capture_and_set_prefixes(self):
        cases = {
            "06_13_2017-ad-ewind-koodous-0054d35c7bc28a76d79e6ba7887c341f": "0054d35c7bc28a76d79e6ba7887c341f",
            "06_16_2017-be-20170216-apps-air.com.playtika.slotomania": "air.com.playtika.slotomania",
            "07_01_2017-be-2016-air.com.playtika.slotomania": "air.com.playtika.slotomania",
            "07_01_2017-be-2016-OK-air.com.playtika.slotomania": "air.com.playtika.slotomania",
            "08_04_2017-be-2015-OK-1-com.CA": "com.CA",
            "08_05_2017-be-2015-OK-3-com.CA": "com.CA",
            "08_06_2017-be-2015-com.july.ndtv": "com.july.ndtv",
        }
        for app_id, expected in cases.items():
            self.assertEqual(clean_data.app_group(app_id), expected, app_id)

    def test_capture_minutes_and_fragments(self):
        df = pd.DataFrame({
            "app_id": ["07_01_2017-be-2016-pkg.a"] * 3,
            "timestamp": pd.to_datetime(["2017-07-01 10:00:00", "2017-07-01 10:00:30", "2017-07-01 10:15:00"]),
            "Total Fwd Packets": [1.0, 2.0, 2.0],
            "Total Backward Packets": [1.0, 0.0, 1.0],
        })
        out = clean_data.add_evaluation_columns(df)
        self.assertEqual(out["minutes_into_capture"].tolist(), [0.0, 0.5, 15.0])
        self.assertEqual(out["is_fragment"].tolist(), [True, True, False])
        self.assertEqual(set(out["app_group"]), {"pkg.a"})
        self.assertNotIn("is_fragment", df.columns)  # input is not modified

    def test_evaluation_columns_are_metadata(self):
        for col in ["app_group", "minutes_into_capture", "is_fragment", "after_reboot"]:
            self.assertIn(col, clean_data.META_COLUMNS)


if __name__ == "__main__":
    unittest.main()

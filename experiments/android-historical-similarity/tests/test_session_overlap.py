"""Recording-session report checks using synthetic captures and the published aggregates."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'scripts'))
from session_overlap import nearest_same_family, render_report, window_table
from hsim.sessions import capture_times


class SessionOverlapReport(unittest.TestCase):
    def test_clock_keeps_written_date_and_duration(self):
        csv = (b'app_id,first_time,last_time\n'
               b'A,2017-01-01 13:30:00,2017-01-01 14:00:00\n'
               b'B,2017-01-02 01:30:00,2017-01-02 01:45:00\n')
        with patch('hsim.sessions.subprocess.run') as read_object:
            read_object.return_value.stdout = csv
            times, digest = capture_times()
        self.assertEqual(times, {'A': (5400, 1800), 'B': (86400 + 5400, 900)})
        self.assertEqual(digest, hashlib.sha256(csv).hexdigest())

    def test_nearest_start_is_not_nearest_interval(self):
        q, r, other = '06_14_2017-q', '06_14_2017-r', '06_14_2017-other'
        times = {q: (0, 60), r: (11 * 3600, 3600), other: (0, 0)}
        rows = nearest_same_family([(q, 'A'), (q, 'absent')], [(r, 'A'), (other, 'B')], times)
        self.assertEqual(rows, [(True, 0., 11.)])

    def test_window_counts_use_only_the_query_reference_set(self):
        times = {'ad': (0, 0), 'ben': (3600, 0), 'near': (7200, 0), 'far': (5 * 3600, 0)}
        labels = {'ad': 1, 'ben': 0, 'near': 1, 'far': 0}
        families = {'ad': 'A', 'ben': '', 'near': 'A', 'far': ''}
        def refs(q):
            return ['near', 'far'] if q == 'ad' else ['far']
        baseline = window_table(['ad', 'ben'], refs, labels, families, times, None)
        masked = window_table(['ad', 'ben'], refs, labels, families, times, 120)
        self.assertEqual(baseline['same_family_left_mean'], 1.)
        self.assertEqual(baseline['adware_queries_zero_left'], 0)
        self.assertEqual(masked['adware_queries_zero_left'], 1)
        self.assertEqual(masked['adware_query_excluded_adware_mean'], 1.)
        self.assertEqual(masked['adware_query_excluded_benign_mean'], 0.)
        self.assertEqual(masked['benign_query_excluded_adware_mean'], 0.)

    def test_published_tables_render_from_saved_aggregates(self):
        evidence = EXP / 'evidence/freeze_20261128'
        aggregates = json.loads((evidence / 'session_overlap.json').read_text())
        self.assertEqual(render_report(aggregates), (evidence / 'session_overlap.md').read_text())

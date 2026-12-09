"""Planificación de lotes completos con aplazamientos, sin llamadas API."""

import unittest

import pandas as pd

from src.build_player_dataset import select_complete_rounds
from src.prepare_ml_dataset import audit_coverage


class RoundDownloadPlanTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = pd.DataFrame({
            "fixture_id": list(range(1, 9)),
            "round": ["Round 1"] * 2 + ["Round 2"] * 2 + ["Round 3"] * 2 + ["Round 4"] * 2,
            # Un aplazado de la ronda 2 y un adelantado de la ronda 4.
            "date": pd.to_datetime([f"2024-08-{n:02d}" for n in [1, 2, 3, 7, 4, 5, 6, 8]], utc=True),
            "status": ["FT"] * 8,
            "home_team_id": [10] * 8, "away_team_id": [20] * 8,
        })
        self.cached = {1, 2, 3}

    def test_whole_rounds_with_minimal_chronological_closure(self):
        ids, plan = select_complete_rounds(self.fixtures, self.cached, 4)
        self.assertEqual(ids, [4, 5, 6, 7])
        self.assertEqual(plan["complete_consecutive_rounds_after_download"], [1, 2, 3])
        self.assertEqual(plan["additional_fixture_ids_for_chronological_continuity"], [7])
        coverage = audit_coverage(self.fixtures, self.cached | set(ids))
        self.assertTrue(coverage["continuous_prefix_from_season_start"])

    def test_insufficient_budget_does_not_start_incomplete_round(self):
        ids, _ = select_complete_rounds(self.fixtures, self.cached, 3)
        self.assertEqual(ids, [])

    def test_no_repeated_downloads(self):
        ids, _ = select_complete_rounds(self.fixtures, set(range(1, 9)), 40)
        self.assertEqual(ids, [])

    def test_nonfinal_fixture_stops_whole_round(self):
        fixtures = self.fixtures.copy()
        fixtures.loc[fixtures.fixture_id.eq(4), "status"] = "NS"
        ids, _ = select_complete_rounds(fixtures, self.cached, 40)
        self.assertEqual(ids, [])

    def test_budget_validation(self):
        for limit in (-1, 41, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                select_complete_rounds(self.fixtures, self.cached, limit)


if __name__ == "__main__":
    unittest.main()

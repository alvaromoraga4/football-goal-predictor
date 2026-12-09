"""Pruebas de orden temporal y ausencia de fuga de información, sin red."""

import unittest

import numpy as np
import pandas as pd

from src.prepare_ml_dataset import (
    HISTORICAL_FEATURES, audit_coverage, build_preliminary_dataset,
)


class HistoricalFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = pd.DataFrame({
            "fixture_id": [1, 2, 3, 4, 5],
            "date": pd.date_range("2024-08-01", periods=5, freq="7D", tz="UTC"),
            "round": ["Round 1", "Round 1", "Round 2", "Round 2", "Round 3"],
            "home_team_id": [10] * 5, "away_team_id": [20] * 5,
            "home_team_name": ["Home"] * 5, "away_team_name": ["Away"] * 5,
        })
        self.players = pd.DataFrame({
            "fixture_id": [1, 2, 3, 4, 5], "player_id": [100] * 5,
            "player_name": ["Player"] * 5, "team_id": [10] * 5,
            "team_name": ["Home"] * 5, "played": [1] * 5,
            "scored": [0, 1, 0, 1, 0], "minutes": [90, 60, 30, 15, 5],
            "shots_total": [1, 2, 3, 4, 5], "shots_on": [0, 1, 2, 3, 4],
            "assists": [0, 1, 0, 0, 1],
        })
        self.coverage = audit_coverage(self.fixtures, set(range(1, 6)))

    def build(self, players=None):
        return build_preliminary_dataset(
            self.players if players is None else players, self.fixtures, self.coverage,
        )

    def test_shift_and_full_window(self):
        frame = self.build()
        self.assertEqual(frame.prior_matches.tolist(), [0, 1, 2, 3, 4])
        self.assertTrue(frame.loc[:2, "scored_last_3"].isna().all())
        self.assertEqual(frame.loc[3, "scored_last_3"], 1)
        self.assertAlmostEqual(frame.loc[3, "scoring_rate_last_3"], 1 / 3)
        self.assertEqual(frame.loc[3, "minutes_last_3_mean"], 60)
        self.assertEqual(frame.loc[3, "shots_last_3_mean"], 2)
        self.assertEqual(frame.loc[3, "shots_on_last_3_mean"], 1)
        self.assertEqual(frame.loc[3, "assists_last_3"], 1)
        self.assertEqual(frame.loc[4, "scored_last_3"], 2)
        self.assertAlmostEqual(frame.loc[4, "prior_scoring_rate"], 0.5)

    def test_current_and_future_values_do_not_change_prior_predictions(self):
        original = self.build()
        changed = self.players.copy()
        changed.loc[3:, ["scored", "minutes", "shots_total", "shots_on", "assists"]] = [0, 100, 20, 15, 5]
        altered = self.build(changed)
        pd.testing.assert_frame_equal(
            original.loc[:3, HISTORICAL_FEATURES], altered.loc[:3, HISTORICAL_FEATURES],
        )
        pd.testing.assert_frame_equal(
            original, self.build(self.players.sample(frac=1, random_state=42)),
        )

    def test_unknowns_are_not_zero_or_ignored_in_rates(self):
        changed = self.players.astype({"scored": float, "shots_total": float})
        changed.loc[1, "scored"] = np.nan
        changed.loc[1, "shots_total"] = np.nan
        frame = self.build(changed)
        self.assertTrue(pd.isna(frame.loc[3, "scored_last_3"]))
        self.assertTrue(pd.isna(frame.loc[3, "shots_last_3_mean"]))
        self.assertTrue(frame.loc[2:, "prior_scoring_rate"].isna().all())

    def test_coverage_gap_disables_history(self):
        ids = {1, 3, 4, 5}
        coverage = audit_coverage(self.fixtures, ids)
        self.assertFalse(coverage["chronologically_continuous"])
        self.assertFalse(coverage["history_features_enabled"])
        frame = build_preliminary_dataset(
            self.players[self.players.fixture_id.isin(ids)], self.fixtures, coverage,
        )
        self.assertTrue(frame[HISTORICAL_FEATURES].isna().all().all())

    def test_midseason_block_is_not_full_season_history(self):
        coverage = audit_coverage(self.fixtures, {3, 4, 5})
        self.assertTrue(coverage["chronologically_continuous"])
        self.assertFalse(coverage["continuous_prefix_from_season_start"])

    def test_partial_last_round_can_be_continuous(self):
        coverage = audit_coverage(self.fixtures, {1, 2, 3})
        self.assertTrue(coverage["history_features_enabled"])
        self.assertEqual(coverage["incomplete_rounds"], ["Round 2"])

    def test_same_time_player_fixtures_rejected(self):
        fixtures = self.fixtures.copy()
        fixtures.loc[1, "date"] = fixtures.loc[0, "date"]
        with self.assertRaises(ValueError):
            build_preliminary_dataset(self.players, fixtures, self.coverage)

    def test_current_match_stats_excluded_and_opponent_correct(self):
        frame = self.build()
        self.assertFalse({"goals", "minutes", "shots_total", "assists", "rating", "played", "substitute"} & set(frame.columns))
        self.assertTrue(frame.is_home.eq(1).all())
        self.assertTrue(frame.opponent_team_id.eq(20).all())


if __name__ == "__main__":
    unittest.main()

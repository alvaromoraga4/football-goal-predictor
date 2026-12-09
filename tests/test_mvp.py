"""Validación del baseline y de los callbacks de Dash, sin API."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from src import model


class MVPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch('requests.sessions.Session.request', side_effect=AssertionError('API forbidden')):
            import app
        cls.app = app

    def test_train_only_imputation_and_temporal_split(self):
        artifact = self.app.MODEL
        self.assertLess(pd.Timestamp(artifact['train_end']), pd.Timestamp(artifact['test_start']))
        train = self.app.DATA.dropna(subset=['scored'])
        train = train[train.date.lt(pd.Timestamp(artifact['test_start']))]
        np.testing.assert_allclose(train[artifact['features']].median(), artifact['pipeline'].named_steps['imputer'].statistics_)
        self.assertTrue(set(artifact['features']).issubset(model.CANDIDATES))
        self.assertNotIn('scored', artifact['features'])

    def test_target_not_used_in_prediction(self):
        player_id = int(self.app.AVAILABLE.iloc[0].player_id)
        expected = model.predict_player_probability(player_id, self.app.DATA, self.app.MODEL)
        changed = self.app.DATA.copy()
        changed['scored'] = 1 - changed.scored
        self.assertEqual(expected, model.predict_player_probability(player_id, changed, self.app.MODEL))
        self.assertTrue(0 <= expected <= 1)
        with self.assertRaises(ValueError):
            model.predict_player_probability(-1, self.app.DATA, self.app.MODEL)

    def test_callbacks_and_graphs_change(self):
        available, artifact = self.app.AVAILABLE, self.app.MODEL
        probabilities = artifact['pipeline'].predict_proba(available[artifact['features']])[:, 1]
        ids = [int(available.iloc[int(np.argmin(probabilities))].player_id), int(available.iloc[int(np.argmax(probabilities))].player_id)]
        self.assertNotEqual(*ids)
        client = self.app.server.test_client()
        for route in ('/', '/_dash-layout', '/_dash-dependencies', '/assets/style.css'):
            with client.get(route) as response:
                self.assertEqual(response.status_code, 200)
        responses = []
        for player_id in ids:
            response = client.post('/_dash-update-component', json={
                'output': '..probability-content.children...player-content.children..',
                'outputs': [{'id': 'probability-content', 'property': 'children'}, {'id': 'player-content', 'property': 'children'}],
                'inputs': [{'id': 'player-select', 'property': 'value', 'value': player_id}, {'id': 'opponent-select', 'property': 'value', 'value': None}],
                'state': [], 'changedPropIds': ['player-select.value'],
            })
            self.assertEqual(response.status_code, 200)
            responses.append(response.get_json())
        def figures(node):
            found = []
            if isinstance(node, dict):
                if node.get('type') == 'Graph':
                    found.append(node['props']['figure'])
                for value in node.values():
                    found.extend(figures(value))
            elif isinstance(node, list):
                for value in node:
                    found.extend(figures(value))
            return found
        first, second = [figures(response) for response in responses]
        self.assertEqual(len(first), 2)
        self.assertNotEqual(first[0]['data'][0]['value'], second[0]['data'][0]['value'])
        self.assertNotEqual(json.dumps(first[1]), json.dumps(second[1]))
        self.assertEqual(len(first[1]['data']), 1)
        self.assertEqual(first[1]['data'][0]['type'], 'bar')
        self.assertNotIn('yaxis2', first[1]['layout'])
        self.assertIsNotNone(self.app.update_player(None))

    def test_opponent_effect_and_no_future_leakage(self):
        player = self.app.AVAILABLE.iloc[0]
        rivals = [int(value) for value in self.app.TEAMS.team_id if value != player.team_id]
        adjustments = [model.adjust_for_opponent(0.1, rival, player.date, self.app.FIXTURES) for rival in rivals]
        self.assertGreater(max(a['probability'] for a in adjustments), min(a['probability'] for a in adjustments))
        changed = self.app.FIXTURES.copy()
        mask = changed.date.ge(player.date.normalize())
        changed.loc[mask, ['home_goals', 'away_goals']] = 99
        expected = model.adjust_for_opponent(0.1, rivals[0], player.date, self.app.FIXTURES)
        self.assertEqual(expected, model.adjust_for_opponent(0.1, rivals[0], player.date, changed))
        fallback = model.adjust_for_opponent(0.1, rivals[0], pd.Timestamp('2024-01-01', tz='UTC'), changed)
        self.assertEqual(fallback['probability'], 0.1)
        self.assertEqual(fallback['matches'], 0)

    def test_profile_and_actual_model_factors(self):
        app = self.app
        def component(node, identity):
            if isinstance(node, (list, tuple)):
                for item in node:
                    found = component(item, identity)
                    if found is not None:
                        return found
            elif hasattr(node, 'to_plotly_json'):
                if getattr(node, 'id', None) == identity:
                    return node
                return component(getattr(node, 'children', None), identity)
        profiles = []
        for _, row in app.AVAILABLE.iloc[:2].iterrows():
            result = app.update_player(int(row.player_id))
            profile = component(result, 'player-profile')
            self.assertIsNotNone(profile)
            self.assertIsNone(component(result, 'prediction-factors'))
            profiles.append(str(profile))
            factors = app.prediction_factor_data(row, {'factor': 1.0, 'matches': 0}, None)
            inputs = app.MODEL['pipeline'].named_steps['imputer'].transform(pd.DataFrame([row])[app.MODEL['features']])[0]
            for factor in factors[:-1]:
                self.assertAlmostEqual(factor['value'], inputs[app.MODEL['features'].index(factor['feature'])])
            missing = row.copy()
            missing['minutes_last_3_mean'] = np.nan
            factors = app.prediction_factor_data(missing, {'factor': 1.0, 'matches': 0}, None)
            entry = next(f for f in factors if f['feature'] == 'minutes_last_3_mean')
            self.assertTrue(entry['imputed'])
            self.assertIn('mediana', entry['note'])
        self.assertNotEqual(*profiles)
        row = app.AVAILABLE.iloc[0]
        first = app.prediction_factor_data(row, {'factor': 0.8, 'matches': 5}, 529)
        second = app.prediction_factor_data(row, {'factor': 1.2, 'matches': 5}, 530)
        self.assertNotEqual(first[-1]['value'], second[-1]['value'])

    def test_ranking_and_rival_callbacks(self):
        rival = int(self.app.TEAMS.iloc[0].team_id)
        ranked = model.rank_players(rival, self.app.FIXTURES, self.app.DATA, self.app.MODEL)
        self.assertEqual(len(ranked), 10)
        self.assertTrue(ranked.probability.is_monotonic_decreasing)
        self.assertFalse(ranked.team_id.eq(rival).any())
        for row in ranked.itertuples():
            base = model.predict_player_probability(row.player_id, self.app.DATA, self.app.MODEL)
            expected = model.adjust_for_opponent(base, rival, row.date, self.app.FIXTURES)['probability']
            self.assertAlmostEqual(row.probability, expected)
        own_id = int(self.app.AVAILABLE.iloc[0].team_id)
        options, selected = self.app.update_opponents(int(self.app.AVAILABLE.iloc[0].player_id), own_id)
        self.assertIsNone(selected)
        self.assertTrue(next(o for o in options if o['value'] == own_id)['disabled'])
        response = self.app.server.test_client().post('/_dash-update-component', json={
            'output': 'ranking-content.children', 'outputs': {'id': 'ranking-content', 'property': 'children'},
            'inputs': [{'id': 'opponent-select', 'property': 'value', 'value': rival}],
            'state': [], 'changedPropIds': ['opponent-select.value'],
        })
        self.assertEqual(response.status_code, 200)
        self.assertIsNotNone(self.app.update_player(int(self.app.AVAILABLE.iloc[0].player_id), rival))


if __name__ == '__main__':
    unittest.main()

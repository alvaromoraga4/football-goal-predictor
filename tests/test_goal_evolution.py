"""Regresión del gráfico de goles: datos ausentes, fechas y caso real de Mbappé."""
import unittest

import pandas as pd

from src.graphics import recent_evolution


class GoalEvolutionTests(unittest.TestCase):
    def test_empty_history_has_visible_message(self):
        figure = recent_evolution(pd.DataFrame())
        self.assertEqual(len(figure.data), 0)
        self.assertEqual(figure.layout.annotations[0].text, "No hay suficientes partidos previos para mostrar la evolución.")

    def test_numeric_conversion_sorting_and_five_match_limit(self):
        history = pd.DataFrame({'date': [f'2024-08-{n:02d}' for n in [6, 2, 1, 5, 4, 3]], 'goals': ['2', '0', '0', '1', '0', '0']})
        trace = recent_evolution(history).data[0]
        self.assertEqual(list(trace.x), ['02/08', '03/08', '04/08', '05/08', '06/08'])
        self.assertEqual(list(trace.y), [0, 0, 0, 1, 2])

    def test_unknown_goals_not_imputed_and_short_history_preserved(self):
        figure = recent_evolution(pd.DataFrame({'date': ['2024-08-01', '2024-08-02'], 'goals': [None, '0']}))
        self.assertEqual(list(figure.data[0].y), [None, 0])
        self.assertEqual(figure.layout.annotations[0].text, 'Sin dato')
        self.assertNotIn('yaxis2', figure.to_dict()['layout'])

    def test_mbappe_callback_history(self):
        import app
        target = app.AVAILABLE.loc[app.AVAILABLE.player_id.eq(278)].iloc[0]
        history = app.STATS.loc[app.STATS.player_id.eq(278) & app.STATS.date.lt(target.date)].sort_values('date').tail(5)
        self.assertEqual(len(history), 5)
        self.assertTrue(history.date.lt(target.date).all())
        figure = recent_evolution(history)
        self.assertEqual(list(figure.data[0].y), [0, 0, 0, 2, 1])
        self.assertEqual(list(figure.data[0].x), ['18/08', '25/08', '29/08', '01/09', '14/09'])


if __name__ == '__main__':
    unittest.main()

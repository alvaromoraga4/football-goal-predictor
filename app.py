"""Aplicación Dash y punto de entrada WSGI para Gunicorn."""

from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html

from src.model import adjust_for_opponent, eligible_players, load_data, load_model, predict_player_probability, rank_players
from src.graphics import probability_gauge, recent_evolution

ROOT = Path(__file__).resolve().parent
MODEL = load_model()
DATA = load_data()
AVAILABLE = eligible_players(DATA, MODEL)
TEAMS = pd.read_csv(ROOT / "data/processed/laliga_teams.csv").sort_values("team_name")
STATS = pd.read_csv(ROOT / "data/processed/player_match_stats_clean.csv")
FIXTURES = pd.read_csv(ROOT / "data/processed/laliga_fixtures_2024.csv")
FIXTURES["date"] = pd.to_datetime(FIXTURES.date, utc=True)
STATS = STATS.merge(FIXTURES[["fixture_id", "date", "round"]], on="fixture_id", validate="many_to_one")

app = Dash(__name__)
server = app.server

app.title = "Liga 2026-2027"


def card(label, value):
    return html.Div([html.Span(label, className="metric-label"), html.Strong(value)], className="metric card")


def prediction_factor_data(row, adjustment, opponent_id):
    """Valores reales antes de escalar; identifica las medianas del pipeline guardado."""
    labels = {
        "prior_scoring_rate": "Frecuencia de gol previa",
        "scoring_rate_last_3": "Frecuencia de gol · últimas 3",
        "minutes_last_3_mean": "Minutos medios · últimas 3",
    }
    factors = []
    for feature, label in labels.items():
        if feature not in MODEL["features"]:
            continue
        value = row[feature]
        imputed = pd.isna(value)
        if imputed:
            index = MODEL["features"].index(feature)
            value = MODEL["pipeline"].named_steps["imputer"].statistics_[index]
        factors.append({
            "feature": feature, "label": label, "value": float(value),
            "display": f"{value:.1%}" if "rate" in feature else f"{value:.1f} min",
            "note": "Sin dato histórico: mediana de entrenamiento utilizada por el modelo." if imputed else "Dato histórico anterior al registro objetivo.",
            "imputed": bool(imputed),
        })
    factors.append({
        "feature": "opponent_factor", "label": "Ajuste defensivo del rival",
        "value": adjustment["factor"], "display": f"{adjustment['factor']:.2f} ×",
        "note": f"Ajuste exploratorio sobre {adjustment['matches']} partidos anteriores del rival." if opponent_id is not None and adjustment["matches"] else "Sin ajuste: rival no seleccionado o sin historial suficiente.",
        "imputed": False,
    })
    return factors


app.layout = html.Main([
    html.Header([html.H1("Liga 2026-2027"), html.P("Jugadores y rendimiento", className="header-subtitle")], className="app-header"),
    html.Section([
        html.Div([html.Label("Seleccionar jugador", htmlFor="player-select"),
            dcc.Dropdown(id="player-select", options=[{"label": f"{r.player_name} · {r.team_name}", "value": int(r.player_id)} for r in AVAILABLE.itertuples()], value=int(AVAILABLE.iloc[0].player_id) if len(AVAILABLE) else None, clearable=False, placeholder="Busca un jugador…"),
        ], className="selector"),
        html.Div([html.Label("Seleccionar equipo rival", htmlFor="opponent-select"), dcc.Dropdown(id="opponent-select", options=[{"label": r.team_name, "value": int(r.team_id)} for r in TEAMS.itertuples()], value=None, placeholder="Selecciona un rival", clearable=True)], className="selector"),
        html.Section([html.H2("Probabilidad estimada de marcar"), html.Div(id="probability-content", **{"aria-live": "polite"})], className="card probability probability-primary"),
    ], className="control-panel"),
    html.Div(id="player-content", **{"aria-live": "polite"}),
    html.Section([html.H2("Jugadores con mayor probabilidad de marcar"), html.P("Top 10", className="note"), html.Div(id="ranking-content", **{"aria-live": "polite"})], className="card ranking"),
], className="page")


@app.callback(Output("opponent-select", "options"), Output("opponent-select", "value"), Input("player-select", "value"), State("opponent-select", "value"))
def update_opponents(player_id, opponent_id):
    row = AVAILABLE.loc[AVAILABLE.player_id.eq(player_id)]
    own_id = int(row.iloc[0].team_id) if len(row) else None
    options = [{"label": r.team_name, "value": int(r.team_id), "disabled": r.team_id == own_id} for r in TEAMS.itertuples()]
    return options, None if opponent_id == own_id else opponent_id


@app.callback(Output("ranking-content", "children"), Input("opponent-select", "value"))
def update_ranking(opponent_id):
    if opponent_id is not None and opponent_id not in set(TEAMS.team_id):
        return html.P("Selecciona un rival válido.")
    ranked = rank_players(opponent_id, FIXTURES, DATA, MODEL)
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(label, scope="col") for label in ["Posición", "Jugador", "Equipo", "Fecha", "Probabilidad"]])),
        html.Tbody([html.Tr([html.Td(index), html.Td(row.player_name), html.Td(row.team_name), html.Td(f"{row.date:%d/%m/%Y}"), html.Td(f"{row.probability:.1%}", className="rank-probability")]) for index, row in enumerate(ranked.itertuples(), start=1)]),
    ]), className="table-scroll")


@app.callback(Output("probability-content", "children"), Output("player-content", "children"), Input("player-select", "value"), Input("opponent-select", "value"))
def update_player(player_id, opponent_id=None):
    if player_id is None or player_id not in set(AVAILABLE.player_id):
        return html.P("Selecciona otro jugador disponible."), html.Div()
    row = AVAILABLE.loc[AVAILABLE.player_id.eq(player_id)].iloc[0]
    if opponent_id is not None and (opponent_id not in set(TEAMS.team_id) or opponent_id == row.team_id):
        return html.P("Selecciona un rival distinto al equipo del jugador."), html.Div()
    base_probability = predict_player_probability(int(player_id), DATA, MODEL)
    adjustment = adjust_for_opponent(base_probability, opponent_id, row.date, FIXTURES)
    probability = adjustment["probability"]
    rival_name = TEAMS.loc[TEAMS.team_id.eq(opponent_id), "team_name"].iloc[0] if opponent_id is not None else "Selecciona un rival"
    # También los gráficos y tarjetas excluyen el partido objetivo.
    history = STATS.loc[STATS.player_id.eq(player_id) & STATS.date.lt(row.date)].sort_values("date").tail(5).copy()
    history["label"] = history.date.dt.strftime("%d/%m")
    def mean_text(column):
        value = history[column].mean()
        return f"{value:.1f}" if pd.notna(value) else "Sin datos"
    goals = history.goals.sum(min_count=1)
    goal_text = "Sin datos" if pd.isna(goals) else f"{goals:.0f}"
    # La posición es contextual, no un predictor; se toma de la última aparición previa.
    position_code = history.iloc[-1]["position"] if len(history) else None
    position = {"G": "Portero", "D": "Defensa", "M": "Centrocampista", "F": "Delantero"}.get(position_code, position_code) if pd.notna(position_code) else "Sin datos"
    profile = html.Dl([
        html.Div([html.Dt(label), html.Dd(value)]) for label, value in [
            ("Nombre", row.player_name), ("Equipo", row.team_name),
            ("Posición", position), ("Partidos previos", str(int(row.prior_matches))),
        ]
    ], id="player-profile", className="player-profile")
    probability_panel = html.Div([html.P(rival_name, className="note"), dcc.Graph(figure=probability_gauge(probability), config={"displayModeBar": False}), profile])
    factors = prediction_factor_data(row, adjustment, opponent_id)
    return probability_panel, html.Div([
        html.Div([html.H2(row.player_name), html.P(f"{row.team_name} · {row.date:%d/%m/%Y} · {row['round']}")], className="player-heading"),
        html.Section([html.H3("Goles en los últimos partidos"), dcc.Graph(figure=recent_evolution(history), config={"displayModeBar": False})], className="card evolution"),
        html.Div([card("Goles conocidos · últimos 5 partidos", goal_text), card("Media de minutos", mean_text("minutes")), card("Media de tiros", mean_text("shots_total")), card("Partidos analizados", str(len(history)))], className="metrics recent-metrics"),
    ])

if __name__ == "__main__":
    app.run(debug=True)

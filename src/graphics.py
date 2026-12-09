"""Visualizaciones del MVP; los valores ausentes no se convierten en ceros."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE = "#245ac4"


def style(figure):
    figure.update_layout(template="plotly_white", font=dict(family="Arial", color="#26364d", size=14), margin=dict(l=40, r=25, t=35, b=45), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return figure


def probability_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%"}, "bar": {"color": BLUE}, "bgcolor": "#edf2fa", "borderwidth": 0},
    ))
    fig.update_layout(height=260)
    return style(fig)


def recent_evolution(history):
    history = history.copy()
    # El CSV limpio ya aplica la conciliación que permite ciertos ceros. No
    # imputar aquí los NaN restantes: no están confirmados por los datos locales.
    history["date"] = pd.to_datetime(history.get("date", pd.Series(dtype=str)), utc=True, errors="coerce")
    history["goals"] = pd.to_numeric(history.get("goals", pd.Series(dtype=float)), errors="coerce")
    history = history.dropna(subset=["date"]).sort_values("date", kind="stable").tail(5)
    if history.empty or history.goals.notna().sum() == 0:
        fig = go.Figure()
        fig.add_annotation(text="No hay suficientes partidos previos para mostrar la evolución.", x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(height=320)
        return style(fig)
    labels = history.date.dt.strftime("%d/%m").tolist()
    # Listas JSON simples y null explícito para los goles aún desconocidos.
    goals_values = [int(value) if pd.notna(value) else None for value in history.goals]
    fig = go.Figure(go.Bar(x=labels, y=goals_values, name="Goles", marker_color=BLUE,
        text=[str(value) if value is not None else "" for value in goals_values], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>Goles: %{y:.0f}<extra></extra>"))
    for label, goals in zip(labels, goals_values):
        if goals is None:
            fig.add_annotation(x=label, y=0, text="Sin dato", showarrow=False, yshift=15)
    fig.update_yaxes(title_text="Número de goles", dtick=1, rangemode="tozero", range=[0, max(1, history.goals.max() if history.goals.notna().any() else 1) + 0.5])
    fig.update_xaxes(title_text="Fecha del partido", type="category")
    fig.update_layout(height=320, showlegend=False, bargap=0.55)
    return style(fig)


def recent_comparison(history):
    # Ejes separados: minutos y conteos no son magnitudes comparables en un eje.
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Goles / partido", "Tiros / partido", "Minutos / partido"])
    for index, column in enumerate(["goals", "shots_total", "minutes"], start=1):
        fig.add_trace(go.Bar(x=["Media"], y=[history[column].mean()], marker_color=BLUE, customdata=[history[column].count()], hovertemplate="%{y:.2f}<br>Registros conocidos: %{customdata}<extra></extra>", showlegend=False), row=1, col=index)
    fig.update_layout(height=300)
    return style(fig)

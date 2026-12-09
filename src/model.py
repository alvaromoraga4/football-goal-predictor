"""Baseline temporal reproducible, sin datos del encuentro objetivo ni acceso API."""

import json
import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/processed/ml_dataset_preliminary.csv"
MODEL_PATH = ROOT / "models/goal_predictor.pkl"
CANDIDATES = ["prior_matches", "prior_scoring_rate", "scoring_rate_last_3", "minutes_last_3_mean", "assists_last_3", "shots_last_3_mean", "shots_on_last_3_mean"]
THRESHOLD = 0.10  # Regla fija para la clase minoritaria, sin optimizar con test.


def load_data():
    frame = pd.read_csv(DATA_PATH)
    frame["date"] = pd.to_datetime(frame.date, utc=True)
    return frame.sort_values(["date", "fixture_id", "player_id"]).reset_index(drop=True)


def train_model():
    frame = load_data().dropna(subset=["scored"])
    dates = frame.date.drop_duplicates().sort_values().tolist()
    cutoff = dates[min(len(dates) - 1, int(len(dates) * 0.8))]
    train, test = frame.loc[frame.date.lt(cutoff)], frame.loc[frame.date.ge(cutoff)]
    if train.scored.nunique() != 2 or test.scored.nunique() != 2:
        raise ValueError("El corte temporal necesita ambas clases en train y test.")
    # Selección e imputación aprendidas exclusivamente en entrenamiento.
    features = [name for name in CANDIDATES if train[name].notna().mean() >= 0.20]
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(train[features], train.scored.astype(int))
    probabilities = pipeline.predict_proba(test[features])[:, 1]
    predicted = probabilities >= THRESHOLD
    metrics = {
        "roc_auc": float(roc_auc_score(test.scored, probabilities)),
        "precision": float(precision_score(test.scored, predicted, zero_division=0)),
        "recall": float(recall_score(test.scored, predicted, zero_division=0)),
        "f1": float(f1_score(test.scored, predicted, zero_division=0)),
    }
    report = {
        "model": "LogisticRegression", "features": features, "metrics": metrics,
        "threshold": THRESHOLD, "train_rows": len(train), "test_rows": len(test),
        "excluded_unknown_targets": int(load_data().scored.isna().sum()),
        "train_end": train.date.max().isoformat(), "test_start": cutoff.isoformat(),
        "train_positive_rate": float(train.scored.mean()), "test_positive_rate": float(test.scored.mean()),
        "train_feature_coverage": {c: float(train[c].notna().mean()) for c in CANDIDATES},
        "sklearn_version": sklearn.__version__,
        "note": "Modelo ajustado solo en train; sin reentrenar con test. Evaluación retrospectiva condicionada a participación. Umbral fijo 0.10.",
    }
    artifact = {"pipeline": pipeline, **report}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with MODEL_PATH.open("wb") as output:
        pickle.dump(artifact, output)
    (MODEL_PATH.parent / "goal_predictor_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact


def load_model():
    """Carga el artefacto propio; permite primer arranque en Render sin descargas."""
    metadata = MODEL_PATH.parent / "goal_predictor_metrics.json"
    if not MODEL_PATH.exists() or not metadata.exists():
        return train_model()
    if json.loads(metadata.read_text(encoding="utf-8"))["sklearn_version"] != sklearn.__version__:
        return train_model()
    with MODEL_PATH.open("rb") as source:
        return pickle.load(source)


def eligible_players(frame, artifact):
    """Última fila disponible; mínimo tres apariciones anteriores y contexto útil."""
    latest = frame.sort_values(["date", "fixture_id"]).groupby("player_id", sort=False).tail(1)
    # La interfaz muestra únicamente registros posteriores al corte de entrenamiento.
    return latest.loc[
        latest.prior_matches.ge(3) & latest.date.ge(pd.Timestamp(artifact["test_start"]))
        & latest[artifact["features"]].notna().sum(axis=1).ge(2)
    ].sort_values("player_name")


def predict_player_probability(player_id: int, frame=None, artifact=None) -> float:
    """Probabilidad retrospectiva de la última fila, usando solo sus features previas."""
    artifact = artifact if artifact is not None else load_model()
    frame = frame if frame is not None else load_data()
    selected = eligible_players(frame, artifact)
    selected = selected.loc[selected.player_id.eq(player_id)]
    if selected.empty:
        raise ValueError("No hay historial previo suficiente para estimar este jugador.")
    return float(artifact["pipeline"].predict_proba(selected[artifact["features"]])[:, 1][0])


def adjust_for_opponent(base_probability: float, opponent_id: int | None, as_of, fixtures: pd.DataFrame):
    """Ajuste exploratorio de odds, independiente del baseline evaluado.

    Usa los últimos cinco resultados del rival de días anteriores al registro
    objetivo. Suaviza goles encajados con tres partidos de la media de liga y
    limita el multiplicador a [0.5, 1.5]. No es una variable entrenada ni calibrada.
    Excluir el mismo día evita incorporar encuentros aún en juego al corte.
    """
    if opponent_id is None:
        return {"probability": base_probability, "factor": 1.0, "matches": 0}
    cutoff = pd.Timestamp(as_of).tz_convert("UTC").normalize()
    prior = fixtures.loc[
        fixtures.date.lt(cutoff) & fixtures.status.isin(["FT", "AET", "PEN"])
    ].dropna(subset=["home_goals", "away_goals"])
    league_mean = (prior.home_goals.sum() + prior.away_goals.sum()) / (2 * len(prior)) if len(prior) else 0
    history = prior.loc[prior.home_team_id.eq(opponent_id) | prior.away_team_id.eq(opponent_id)].sort_values(["date", "fixture_id"]).tail(5)
    if history.empty or league_mean <= 0:
        return {"probability": base_probability, "factor": 1.0, "matches": len(history)}
    conceded = history.away_goals.where(history.home_team_id.eq(opponent_id), history.home_goals)
    factor = float(((conceded.sum() + 3 * league_mean) / (len(history) + 3) / league_mean))
    factor = min(1.5, max(0.5, factor))
    probability = base_probability * factor / (1 - base_probability + base_probability * factor)
    return {"probability": float(probability), "factor": factor, "matches": len(history)}


def rank_players(opponent_id, fixtures, frame=None, artifact=None):
    """Ranking del mismo modelo y ajuste, con el corte propio de cada jugador."""
    artifact = artifact if artifact is not None else load_model()
    frame = frame if frame is not None else load_data()
    ranked = eligible_players(frame, artifact).copy()
    if opponent_id is not None:
        ranked = ranked.loc[~ranked.team_id.eq(opponent_id)].copy()
    if ranked.empty:
        ranked["probability"] = pd.Series(dtype=float)
        return ranked
    ranked["base_probability"] = artifact["pipeline"].predict_proba(ranked[artifact["features"]])[:, 1]
    ranked["probability"] = [adjust_for_opponent(row.base_probability, opponent_id, row.date, fixtures)["probability"] for row in ranked.itertuples()]
    return ranked.sort_values(["probability", "player_name"], ascending=[False, True]).head(10)


if __name__ == "__main__":
    artifact = train_model()
    print(json.dumps({"features": artifact["features"], "metrics": artifact["metrics"], "threshold": artifact["threshold"], "players": len(eligible_players(load_data(), artifact))}, indent=2))

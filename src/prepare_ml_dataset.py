"""Auditoría de cobertura y variables previas al partido, sin acceso a la API."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "raw" / "player_stats"
FIXTURE_CONTEXT = [
    "fixture_id", "date", "round", "home_team_id", "away_team_id",
    "home_team_name", "away_team_name",
]
HISTORICAL_FEATURES = [
    "prior_matches", "scored_last_3", "scoring_rate_last_3",
    "minutes_last_3_mean", "shots_last_3_mean", "shots_on_last_3_mean",
    "assists_last_3", "prior_scoring_rate",
]


def audit_coverage(fixtures: pd.DataFrame, cache_ids: set[int]) -> dict:
    """Distingue continuidad temporal, jornadas completas e historial desde el inicio."""
    if fixtures.fixture_id.duplicated().any() or fixtures.date.isna().any():
        raise ValueError("Fixtures con identificadores duplicados o fechas ausentes.")
    if not cache_ids or cache_ids - set(fixtures.fixture_id):
        raise ValueError("La caché está vacía o incluye fixtures ajenos al CSV.")
    cached = fixtures.loc[fixtures.fixture_id.isin(cache_ids)].sort_values(["date", "fixture_id"])
    start, end = cached.date.min(), cached.date.max()
    interval = fixtures.loc[fixtures.date.between(start, end)]
    missing_interval = sorted(set(interval.fixture_id) - cache_ids)
    missing_prefix = sorted(set(fixtures.loc[fixtures.date.le(end), "fixture_id"]) - cache_ids)
    rounds = []
    for name in cached["round"].drop_duplicates():
        all_round = fixtures.loc[fixtures["round"].eq(name)]
        selected = cached.loc[cached["round"].eq(name)]
        rounds.append({
            "round": name, "cached_fixtures": len(selected),
            "expected_fixtures": len(all_round),
            "complete": len(selected) == len(all_round),
            "missing_fixture_ids": sorted(set(all_round.fixture_id) - cache_ids),
        })
    adequate = not missing_prefix
    return {
        "fixture_ids": [int(value) for value in cached.fixture_id],
        "cached_fixture_count": len(cached), "min_date_utc": start.isoformat(),
        "max_date_utc": end.isoformat(), "rounds": rounds,
        "incomplete_rounds": [row["round"] for row in rounds if not row["complete"]],
        "represented_team_count": len(set(cached.home_team_id) | set(cached.away_team_id)),
        "chronologically_continuous": not missing_interval,
        "missing_fixture_ids_within_date_interval": missing_interval,
        "continuous_prefix_from_season_start": adequate,
        "missing_fixture_ids_before_or_at_cache_end": missing_prefix,
        "history_features_enabled": adequate,
        "coverage_note": (
            "Prefijo cronológico completo desde el inicio de LaLiga 2024/25. Una última "
            "jornada parcial no rompe la continuidad si sus partidos restantes son posteriores."
            if adequate else
            "Cobertura insuficiente: hay partidos anteriores no cacheados. No se calculan "
            "features de últimos N ni tasas como si el historial estuviese completo."
        ),
        "history_scope": "Apariciones con participación confirmada en LaLiga 2024/25; no historial de otras temporadas o competiciones.",
        "window_policy": "shift(1) antes de todo rolling/expanding; últimos 3 exige tres apariciones previas con tres valores conocidos.",
        "prior_scoring_rate_policy": "Media de scored anterior solo si todas las etiquetas de apariciones previas son conocidas; si alguna es NaN, la tasa permanece NaN.",
        "prior_matches_policy": "Número de apariciones anteriores observadas. Cero significa ausencia de apariciones previas, no imputación de una estadística.",
        "participation_note": "Dataset condicionado a participar; no incluye suplentes que no jugaron ni participación dudosa. No representa por sí solo la probabilidad de jugar.",
        "excluded_current_match_fields": [
            "position", "rating", "captain", "substitute", "minutes", "goals", "assists",
            "shots_total", "shots_on", "passes_total", "passes_key", "passes_accuracy",
            "tackles_total", "interceptions", "duels_total", "duels_won", "fouls_drawn",
            "fouls_committed", "yellow_cards", "red_cards", "penalty_scored", "penalty_missed",
            "played", "participation_reason", "goals_imputed_zero",
        ],
        "predictor_allowlist": ["player_id", "team_id", "opponent_team_id", "is_home", *HISTORICAL_FEATURES],
        "target": "scored",
    }


def build_preliminary_dataset(players: pd.DataFrame, fixtures: pd.DataFrame, coverage: dict) -> pd.DataFrame:
    """Separa el target de los predictores y usa únicamente apariciones anteriores."""
    if players.duplicated(["fixture_id", "player_id"]).any():
        raise ValueError("Hay registros jugador-partido duplicados.")
    if players[["fixture_id", "player_id", "team_id"]].isna().any().any():
        raise ValueError("Hay identificadores ausentes.")
    if not players.scored.dropna().isin([0, 1]).all():
        raise ValueError("scored debe contener únicamente 0, 1 o NaN.")
    if set(players.fixture_id) != set(coverage["fixture_ids"]):
        raise ValueError("El CSV limpio no representa exactamente los fixtures en caché.")
    if not players.played.eq(1).all() or not players.minutes.gt(0).all():
        raise ValueError("El CSV limpio contiene registros sin participación confirmada.")
    frame = players.merge(fixtures[FIXTURE_CONTEXT], on="fixture_id", how="left", validate="many_to_one")
    if frame.date.isna().any():
        raise ValueError("Hay filas sin contexto del fixture.")
    home = frame.team_id.eq(frame.home_team_id)
    away = frame.team_id.eq(frame.away_team_id)
    if not (home ^ away).all():
        raise ValueError("Hay equipos que no corresponden al fixture.")
    frame["is_home"] = home.astype(int)
    frame["opponent_team_id"] = frame.away_team_id.where(home, frame.home_team_id)
    frame["opponent_team_name"] = frame.away_team_name.where(home, frame.home_team_name)
    frame = frame.sort_values(["player_id", "date", "fixture_id"]).reset_index(drop=True)
    if frame.duplicated(["player_id", "date"]).any():
        raise ValueError("Un jugador tiene varios partidos simultáneos; no se puede ordenar su historial.")
    for column in HISTORICAL_FEATURES:
        frame[column] = np.nan
    # Contador auditable; no es un predictor si la cobertura tiene huecos.
    frame["observed_prior_matches"] = 0
    for _, group in frame.groupby("player_id", sort=False):
        index = group.index
        prior_count = pd.Series(range(1, len(group) + 1), index=index).shift(1, fill_value=0)
        frame.loc[index, "observed_prior_matches"] = prior_count
        if not coverage["history_features_enabled"]:
            continue
        frame.loc[index, "prior_matches"] = prior_count
        for source, target, operation in (
            ("scored", "scored_last_3", "sum"),
            ("scored", "scoring_rate_last_3", "mean"),
            ("minutes", "minutes_last_3_mean", "mean"),
            ("shots_total", "shots_last_3_mean", "mean"),
            ("shots_on", "shots_on_last_3_mean", "mean"),
            ("assists", "assists_last_3", "sum"),
        ):
            previous = pd.to_numeric(group[source], errors="raise").shift(1)
            frame.loc[index, target] = getattr(previous.rolling(3, min_periods=3), operation)()
        previous_scored = pd.to_numeric(group.scored, errors="raise").shift(1)
        prior_rate = previous_scored.expanding(min_periods=1).mean()
        known_count = previous_scored.expanding(min_periods=1).count()
        frame.loc[index, "prior_scoring_rate"] = prior_rate.where(known_count.eq(prior_count) & prior_count.gt(0))
    # Lista explícita: ninguna estadística del partido actual sale como predictor.
    columns = [
        "fixture_id", "player_id", "player_name", "team_id", "team_name",
        *FIXTURE_CONTEXT[1:], "is_home", "opponent_team_id", "opponent_team_name",
        "observed_prior_matches", *HISTORICAL_FEATURES, "scored",
    ]
    return frame[columns].sort_values(["date", "fixture_id", "player_id"]).reset_index(drop=True)


def main():
    fixtures = pd.read_csv(PROCESSED / "laliga_fixtures_2024.csv")
    fixtures["date"] = pd.to_datetime(fixtures.date, utc=True, errors="raise")
    cache_ids = {int(path.stem) for path in CACHE.glob("*.json") if path.stem.isdigit()}
    coverage = audit_coverage(fixtures, cache_ids)
    # Guardar primero la auditoría, antes de construir cualquier feature.
    coverage_path = PROCESSED / "cache_coverage_summary.json"
    coverage_path.write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Fixtures en caché: {len(cache_ids)}; equipos: {coverage['represented_team_count']}")
    print(f"Fechas UTC: {coverage['min_date_utc']} a {coverage['max_date_utc']}")
    for row in coverage["rounds"]:
        print(f"{row['round']}: {row['cached_fixtures']}/{row['expected_fixtures']} fixtures; completa={row['complete']}")
    print(coverage["coverage_note"])
    players = pd.read_csv(PROCESSED / "player_match_stats_clean.csv")
    result = build_preliminary_dataset(players, fixtures, coverage)
    path = PROCESSED / "ml_dataset_preliminary.csv"
    result.to_csv(path, index=False)
    print(f"Filas: {len(result)}; jugadores: {result.player_id.nunique()}")
    print("Distribución scored (NaN incluido):")
    print(result.scored.value_counts(dropna=False).to_string())
    buckets = result.observed_prior_matches.clip(upper=5).value_counts().reindex(range(6), fill_value=0)
    print("Filas con partidos previos observados (5 = 5 o más):")
    print(buckets.to_string())
    last_3 = [column for column in HISTORICAL_FEATURES if "last_3" in column]
    summary = {
        "cached_fixture_count": len(cache_ids),
        "complete_rounds": [row["round"] for row in coverage["rounds"] if row["complete"]],
        "min_date_utc": coverage["min_date_utc"], "max_date_utc": coverage["max_date_utc"],
        "chronologically_continuous": coverage["chronologically_continuous"],
        "continuous_prefix_from_season_start": coverage["continuous_prefix_from_season_start"],
        "rows": len(result), "unique_players": int(result.player_id.nunique()),
        "scored_0": int(result.scored.eq(0).sum()), "scored_1": int(result.scored.eq(1).sum()),
        "scored_unknown": int(result.scored.isna().sum()),
        "rows_by_prior_matches": {str(k) if k < 5 else "5+": int(v) for k, v in buckets.items()},
        "scored_last_3_available_rows": int(result.scored_last_3.notna().sum()),
        "last_3_available_rows_by_feature": {c: int(result[c].notna().sum()) for c in last_3},
        "last_3_available_percent_by_feature": {c: round(float(result[c].notna().mean() * 100), 2) for c in last_3},
        "all_last_3_available_percent": round(float(result[last_3].notna().all(axis=1).mean() * 100), 2),
        "any_last_3_available_percent": round(float(result[last_3].notna().any(axis=1).mean() * 100), 2),
    }
    (PROCESSED / "ml_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Resumen de disponibilidad histórica:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Nulos de features históricas:")
    print(result[HISTORICAL_FEATURES].isna().sum().to_string())
    print("Primeras 10 filas, orden cronológico:")
    print(result.head(10).to_string(index=False))
    print(f"CSV: {path.relative_to(ROOT).as_posix()}")
    print(f"Auditoría: {coverage_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

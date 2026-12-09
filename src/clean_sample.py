"""Limpieza conservadora y reproducible de la muestra, exclusivamente local."""

import io
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .etl import player_stats_to_dataframe
else:
    from etl import player_stats_to_dataframe


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ANALYZED = [
    "minutes", "goals", "assists", "shots_total", "shots_on", "passes_total",
    "passes_key", "tackles_total", "interceptions", "duels_total", "duels_won",
    "yellow_cards", "red_cards",
]


def clean_sample_frame(frame: pd.DataFrame, fixtures: pd.DataFrame):
    """Clasifica participación y contrasta goles por equipo con el marcador.

    played es nullable: los casos contradictorios no se fuerzan a 0 ni a 1.
    Los goles nulos solo se imputan para grupos completos conciliados.
    """
    audit = frame.copy()
    if audit.duplicated(["fixture_id", "player_id"]).any():
        raise ValueError("Hay duplicados jugador-partido; revisar antes de limpiar.")
    if (audit[ANALYZED].lt(0)).any().any():
        raise ValueError("Hay estadísticas negativas; revisar antes de limpiar.")
    activity = [c for c in ANALYZED if c not in ("minutes", "yellow_cards", "red_cards")]
    # Un cero en tarjetas o penaltis no demuestra participación.
    evidence = audit[activity].gt(0).any(axis=1) | audit["rating"].notna()
    played = audit["minutes"].gt(0)
    unused = (
        (audit["minutes"].isna() | audit["minutes"].eq(0))
        & audit["substitute"].eq(True) & ~evidence
    )
    audit["played"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    audit.loc[played, "played"] = 1
    audit.loc[unused, "played"] = 0
    audit["participation_reason"] = "dudoso: minutos ausentes o contradictorios"
    audit.loc[played, "participation_reason"] = "minutos positivos"
    audit.loc[unused, "participation_reason"] = "suplente sin minutos ni evidencia de actividad"
    audit["goals_imputed_zero"] = False
    reconciliation = []
    for (fixture_id, team_id), group in audit.groupby(["fixture_id", "team_id"]):
        match = fixtures.loc[fixtures.fixture_id.eq(fixture_id)]
        if len(match) != 1:
            raise ValueError("No se encontró un marcador único para el fixture.")
        match = match.iloc[0]
        if team_id == match.home_team_id:
            team_goals = match.home_goals
        elif team_id == match.away_team_id:
            team_goals = match.away_goals
        else:
            raise ValueError("El equipo no corresponde al fixture.")
        participants = group.loc[group.played.eq(1)]
        known_goals = participants.goals.sum(min_count=1)
        # La comparación no trata el sumatorio de todos los nulos como un cero.
        accounted = (
            pd.notna(team_goals) and (known_goals == team_goals or team_goals == 0)
            and group.played.notna().all()
            and group.loc[~group.played.eq(1), "goals"].fillna(0).eq(0).all()
            and match.status in ("FT", "AET")
        )
        reconciliation.append({
            "fixture_id": fixture_id, "team_id": team_id,
            "team_goals": team_goals, "known_player_goals": known_goals,
            "zero_imputation_allowed": bool(accounted),
        })
        if accounted:
            indices = participants.index[participants.goals.isna()]
            audit.loc[indices, "goals"] = 0
            audit.loc[indices, "goals_imputed_zero"] = True
    audit["scored"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    known = audit.played.eq(1) & audit.goals.notna()
    audit.loc[known, "scored"] = audit.loc[known, "goals"].gt(0).astype("Int64")
    clean = audit.loc[audit.played.eq(1)].copy()
    return clean, audit, pd.DataFrame(reconciliation)


def main():
    source = pd.read_csv(PROCESSED / "sample_player_match_stats.csv")
    fixtures = pd.read_csv(PROCESSED / "laliga_fixtures_2024.csv")
    raw_frames = []
    for fixture_id in source.fixture_id.unique():
        path = ROOT / "data" / "raw" / "player_stats" / f"{int(fixture_id)}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("parameters", {}).get("fixture")) != str(int(fixture_id)):
            raise ValueError("Un JSON no corresponde al fixture indicado.")
        raw_frames.append(player_stats_to_dataframe(payload, int(fixture_id)))
    # Verifica que cada valor del CSV es el observado en los JSON, incluso los null.
    raw = pd.concat(raw_frames, ignore_index=True)
    raw = pd.read_csv(io.StringIO(raw.to_csv(index=False)))
    keys = ["fixture_id", "player_id"]
    pd.testing.assert_frame_equal(
        source.sort_values(keys).reset_index(drop=True),
        raw.sort_values(keys).reset_index(drop=True), check_dtype=False,
    )
    clean, audit, reconciliation = clean_sample_frame(source, fixtures)
    clean_path = PROCESSED / "sample_player_match_stats_clean.csv"
    clean.to_csv(clean_path, index=False)
    audit.to_csv(PROCESSED / "sample_player_match_stats_audit.csv", index=False)
    positive = int(clean.scored.eq(1).sum())
    negative = int(clean.scored.eq(0).sum())
    unknown = int(clean.scored.isna().sum())
    summary = (
        f"Filas originales: {len(source)}\nJugadores que participaron: {len(clean)}\n"
        f"Jugadores descartados: {len(source) - len(clean)}\n"
        f"Suplentes sin participación: {int(audit.played.eq(0).sum())}\n"
        f"Participación dudosa: {int(audit.played.isna().sum())}\n"
        f"scored=0: {negative}; scored=1: {positive}; scored=NaN: {unknown}\n"
        f"Porcentaje observado de goleadores sobre participantes: {positive / len(clean):.2%}\n"
        f"Porcentaje sobre etiquetas conocidas: {positive / (positive + negative):.2%}\n"
        f"Goles nulos completados con cero: {int(clean.goals_imputed_zero.sum())}\n"
    )
    analysis = pd.DataFrame({
        "nulos_original": source[ANALYZED].isna().sum(),
        "nulos_participantes_antes": source.loc[audit.played.eq(1), ANALYZED].isna().sum(),
        "nulos_limpio": clean[ANALYZED].isna().sum(),
    })
    report = (
        "# Limpieza de la muestra de jugadores\n\n"
        "Proceso local, sin peticiones API. El CSV original y los cinco JSON no se modifican. "
        "Se comprobó igualdad de todos los valores CSV/JSON antes de limpiar.\n\n"
        "## Participación\n\n"
        "`played=1`: minutes > 0. `played=0`: suplente, minutes nulo o cero, "
        "sin valoración ni conteos positivos de actividad. Es una clasificación apoyada en "
        "el patrón de los JSON, no una confirmación mediante eventos de sustitución. "
        "Un cero en tarjetas/penaltis no demuestra participación. Otros casos quedan "
        "con played nulo como dudosos. La muestra limpia solo incluye played=1.\n\n"
        "## Nulos y objetivo\n\n"
        "Los JSON contienen null explícitos; eso por sí solo no confirma un cero. "
        "Solo se completan goals nulos de participantes cuando la suma de goles individuales "
        "conocidos coincide con el marcador del equipo (o el equipo marcó cero), todos sus "
        "registros tienen participación clasificada y el partido terminó sin tanda de penaltis. "
        "La conciliación es evidencia suficiente para esta etiqueta preliminar, no una regla "
        "general para futuras descargas. Se marca cada imputación con goals_imputed_zero.\n\n"
        "No se completan minutes, assists, shots_total, shots_on, passes_total, passes_key, "
        "tackles_total, interceptions, duels_total, duels_won ni otros conteos: no hay evidencia "
        "independiente suficiente. assists y tarjetas ya tienen ceros explícitos y no tienen "
        "nulos entre participantes. rating y passes_accuracy también conservan los nulos.\n\n"
        "`scored=1`: participante con goals > 0; `scored=0`: participante con goals=0 "
        "explícito o conciliado; desconocido si no participó o si los goles siguen sin "
        "confirmarse. Los marcadores suman 13 goles y los registros individuales conocidos 10. "
        "Las discrepancias podrían corresponder a autogoles o datos incompletos; no se "
        "determina su causa con los archivos disponibles.\n\n"
        "## Resumen\n\n```text\n" + summary + "```\n\n"
        "El porcentaje sobre todos los participantes usa solo goleadores confirmados; "
        "con etiquetas desconocidas no debe interpretarse como prevalencia exacta. "
        "El porcentaje sobre etiquetas conocidas usa un denominador diferente.\n\n"
        "## Conciliación por fixture y equipo\n\n```text\n"
        + reconciliation.to_string(index=False) + "\n```\n\n"
        "## Análisis de nulos\n\n```text\n" + analysis.to_string() + "\n```\n\n"
        "## Nulos restantes, todas las columnas\n\n```text\n"
        + clean.isna().sum().to_string() + "\n```\n\n"
        "El CSV sample_player_match_stats_audit.csv conserva las 223 filas con played, "
        "scored, motivo de participación e indicador de imputación para revisión.\n\n"
        "Reproducir: `python src/clean_sample.py`. No realiza consultas de red.\n"
    )
    report_path = ROOT / "docs" / "sample_player_match_stats_cleaning.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(summary)
    print("Nulos restantes por columna:")
    print(clean.isna().sum().to_string())
    print(f"CSV limpio: {clean_path.relative_to(ROOT).as_posix()}")
    print(f"Documentación: {report_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

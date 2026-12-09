"""Amplía la caché de jugadores con un presupuesto explícito y limpia toda la caché."""

import argparse
import io
import json
from pathlib import Path
import sys
import time

import pandas as pd

if __package__:
    from .clean_sample import clean_sample_frame
    from .etl import get_fixture_player_stats, player_stats_to_dataframe
else:
    from clean_sample import clean_sample_frame
    from etl import get_fixture_player_stats, player_stats_to_dataframe


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "raw" / "player_stats"
MAX_REQUESTS = 40
REQUEST_INTERVAL = 6.5  # Espaciado para mantener menos de 10 peticiones/minuto.


def select_new_fixtures(fixtures: pd.DataFrame, cached_ids: set[int], limit: int) -> list[int]:
    """Selecciona, en orden del CSV, solo finalizados ausentes de la caché."""
    if type(limit) is not int or not 0 <= limit <= MAX_REQUESTS:
        raise ValueError("El presupuesto debe ser un entero entre 0 y 40.")
    eligible = fixtures.loc[fixtures.status.isin(["FT", "AET", "PEN"]), "fixture_id"]
    if eligible.isna().any():
        raise ValueError("Hay fixture_id nulos en los partidos finalizados.")
    return [int(value) for value in eligible.drop_duplicates() if int(value) not in cached_ids][:limit]


def read_cached_frame(path: Path, fixture_id: int) -> pd.DataFrame:
    """Comprueba identidad y estructura; nunca repara cachés consultando la API."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or str(payload.get("parameters", {}).get("fixture")) != str(fixture_id):
        raise ValueError(f"El JSON {path.name} no corresponde a su fixture.")
    return player_stats_to_dataframe(payload, fixture_id)


def select_complete_rounds(fixtures: pd.DataFrame, cached_ids: set[int], limit: int):
    """Completa jornadas consecutivas y su cierre cronológico sin superar el límite.

    Los aplazamientos/adelantos pueden exigir fixtures de jornadas posteriores:
    se incluyen solo los que preceden a la fecha final del bloque propuesto.
    """
    select_new_fixtures(fixtures, cached_ids, limit)  # Validación del presupuesto.
    ordered = fixtures.copy()
    ordered["date"] = pd.to_datetime(ordered.date, utc=True, errors="raise")
    numbers = ordered["round"].str.extract(r"(\d+)$")[0]
    if numbers.isna().any() or ordered.date.isna().any():
        raise ValueError("Hay jornadas o fechas inválidas.")
    if cached_ids - set(ordered.fixture_id):
        raise ValueError("La caché contiene fixtures ajenos al CSV.")
    ordered["round_number"] = numbers.astype(int)
    ordered = ordered.sort_values(["round_number", "date", "fixture_id"])
    selected = set(cached_ids)
    for _, group in ordered.groupby("round_number", sort=True):
        candidate = selected | set(group.fixture_id)
        end = ordered.loc[ordered.fixture_id.isin(candidate), "date"].max()
        candidate |= set(ordered.loc[ordered.date.le(end), "fixture_id"])
        needed = ordered.loc[ordered.fixture_id.isin(candidate - cached_ids)]
        if len(candidate - cached_ids) > limit or not needed.status.isin(["FT", "AET", "PEN"]).all():
            break
        selected = candidate
    new_ids = [int(value) for value in ordered.loc[ordered.fixture_id.isin(selected - cached_ids), "fixture_id"]]
    complete_rounds = []
    complete_prefix_ids = set()
    for number, group in ordered.groupby("round_number", sort=True):
        if not set(group.fixture_id).issubset(selected):
            break
        complete_rounds.append(int(number))
        complete_prefix_ids |= set(group.fixture_id)
    plan = {
        "initial_cached_fixture_count": len(cached_ids),
        "request_budget": limit, "planned_new_fixture_count": len(new_ids),
        "planned_new_fixture_ids": new_ids,
        "complete_consecutive_rounds_after_download": complete_rounds,
        "additional_fixture_ids_for_chronological_continuity": sorted((selected - complete_prefix_ids) - cached_ids),
        "selection_note": "Orden jornada/fecha. Se completan jornadas enteras; solo se añaden partidos adelantados necesarios para cerrar huecos anteriores a la última fecha cubierta.",
    }
    return new_ids, plan


def build_dataset(new_fixtures: int = 0, complete_rounds: bool = False):
    """Por defecto procesa solo la caché. La descarga exige un presupuesto explícito.

    No hay reintentos. Ante un fallo, se detiene conservando los JSON ya guardados.
    """
    fixtures = pd.read_csv(PROCESSED / "laliga_fixtures_2024.csv")
    if fixtures.fixture_id.duplicated().any():
        raise ValueError("El CSV de fixtures contiene identificadores duplicados.")
    cached = {int(path.stem): path for path in CACHE.glob("*.json") if path.stem.isdigit()}
    # Validar los originales antes de gastar cuota.
    frames = {fixture_id: read_cached_frame(path, fixture_id) for fixture_id, path in cached.items()}
    if set(cached) - set(fixtures.fixture_id):
        raise ValueError("La caché contiene fixtures ajenos al CSV de LaLiga.")
    plan = None
    if complete_rounds:
        selected, plan = select_complete_rounds(fixtures, set(cached), new_fixtures)
        (PROCESSED / "player_stats_expansion_plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    else:
        selected = select_new_fixtures(fixtures, set(cached), new_fixtures)
    print(f"Fixtures existentes: {len(cached)}; nuevos seleccionados: {selected}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    calls = 0
    downloaded = 0
    last_call = None
    for fixture_id in selected:
        path = CACHE / f"{fixture_id}.json"
        if path.exists():
            frames[fixture_id] = read_cached_frame(path, fixture_id)
            continue
        if calls >= MAX_REQUESTS or calls >= new_fixtures:
            raise RuntimeError("Se alcanzó el presupuesto de peticiones.")
        if last_call is not None:
            time.sleep(max(0, REQUEST_INTERVAL - (time.monotonic() - last_call)))
        calls += 1
        last_call = time.monotonic()
        print(f"Petición real {calls}/{new_fixtures}: fixture {fixture_id}", flush=True)
        payload = get_fixture_player_stats(fixture_id)
        with path.open("x", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
        downloaded += 1
        frames[fixture_id] = read_cached_frame(path, fixture_id)
    # Volver a enumerar para incluir todos los JSON, no solo el lote nuevo.
    cached = {int(path.stem): path for path in CACHE.glob("*.json") if path.stem.isdigit()}
    for fixture_id, path in cached.items():
        if fixture_id not in frames:
            frames[fixture_id] = read_cached_frame(path, fixture_id)
    if not frames or set(frames) - set(fixtures.fixture_id):
        raise ValueError("No hay caché válida o contiene fixtures ajenos al CSV.")
    source = pd.concat([frames[key] for key in sorted(frames)], ignore_index=True)
    if source.empty:
        raise ValueError("Los JSON no contienen estadísticas de jugadores.")
    # Igual lectura y tipos que la muestra original, sin rellenar valores ausentes.
    source = pd.read_csv(io.StringIO(source.to_csv(index=False)))
    clean, audit, reconciliation = clean_sample_frame(source, fixtures)
    summary = {
        "fixtures_in_cache": len(cached),
        "new_fixtures_downloaded": downloaded,
        "real_requests": calls,
        "total_rows_before_cleaning": len(source),
        "participating_player_match_rows": len(clean),
        "discarded_rows": len(source) - len(clean),
        "uncertain_participation_rows": int(audit.played.isna().sum()),
        "scored_0": int(clean.scored.eq(0).sum()),
        "scored_1": int(clean.scored.eq(1).sum()),
        "scored_unknown": int(clean.scored.isna().sum()),
        "scored_unknown_percent": round(float(clean.scored.isna().mean() * 100), 2) if len(clean) else None,
        "unique_participating_players": int(clean.player_id.nunique()),
        "unique_players_before_cleaning": int(source.player_id.nunique()),
        "goals_imputed_zero": int(clean.goals_imputed_zero.sum()),
        "empty_cached_fixtures": [key for key, value in sorted(frames.items()) if value.empty],
        "selection_plan": plan,
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    source.to_csv(PROCESSED / "player_match_stats.csv", index=False)
    clean.to_csv(PROCESSED / "player_match_stats_clean.csv", index=False)
    audit.to_csv(PROCESSED / "player_match_stats_audit.csv", index=False)
    reconciliation.to_csv(PROCESSED / "player_match_stats_goal_reconciliation.csv", index=False)
    (PROCESSED / "player_match_stats_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("CSV limpio: data/processed/player_match_stats_clean.csv", flush=True)
    return clean, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-fixtures", type=int, default=0, help="Presupuesto de nuevos fixtures (0–40). Por defecto, solo caché.")
    parser.add_argument("--complete-rounds", action="store_true", help="Completar jornadas consecutivas con cierre cronológico, dentro del presupuesto.")
    args = parser.parse_args()
    try:
        build_dataset(args.new_fixtures, complete_rounds=args.complete_rounds)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}. No se reintentará automáticamente.", file=sys.stderr)
        sys.exit(1)

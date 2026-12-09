"""Conexión con API-Football y extracción controlada de equipos y partidos."""

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
import pandas as pd
import requests


ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
BASE_URL = "https://v3.football.api-sports.io"
REQUEST_TIMEOUT = 15
LALIGA_ID = 140
# Temporada 2024/25, disponible en el plan Free en 2026.
LALIGA_SEASON = 2024
TEAMS_CSV_PATH = ENV_PATH.parent / "data" / "processed" / "laliga_teams.csv"
TEAM_COLUMNS = ["team_id", "team_name", "country", "founded", "venue_name", "venue_city"]
FIXTURES_CSV_PATH = ENV_PATH.parent / "data" / "processed" / "laliga_fixtures_2024.csv"
FIXTURE_FIELDS = {
    "fixture.id": "fixture_id",
    "fixture.date": "date",
    "league.round": "round",
    "fixture.status.short": "status",
    "teams.home.id": "home_team_id",
    "teams.home.name": "home_team_name",
    "teams.away.id": "away_team_id",
    "teams.away.name": "away_team_name",
    "goals.home": "home_goals",
    "goals.away": "away_goals",
}
FIXTURE_COLUMNS = list(FIXTURE_FIELDS.values())
PLAYER_STATS_DIR = ENV_PATH.parent / "data" / "raw" / "player_stats"
PLAYER_STATS_CSV_PATH = ENV_PATH.parent / "data" / "processed" / "sample_player_match_stats.csv"
PLAYER_STAT_FIELDS = {
    "games.position": "position", "games.rating": "rating",
    "games.captain": "captain", "games.substitute": "substitute",
    "games.minutes": "minutes", "goals.total": "goals", "goals.assists": "assists",
    "shots.total": "shots_total", "shots.on": "shots_on",
    "passes.total": "passes_total", "passes.key": "passes_key",
    "passes.accuracy": "passes_accuracy", "tackles.total": "tackles_total",
    "tackles.interceptions": "interceptions", "duels.total": "duels_total",
    "duels.won": "duels_won", "fouls.drawn": "fouls_drawn",
    "fouls.committed": "fouls_committed", "cards.yellow": "yellow_cards",
    "cards.red": "red_cards", "penalty.scored": "penalty_scored",
    "penalty.missed": "penalty_missed",
}
PLAYER_STATS_COLUMNS = [
    "fixture_id", "team_id", "team_name", "player_id", "player_name",
    *PLAYER_STAT_FIELDS.values(),
]

load_dotenv(dotenv_path=ENV_PATH)


def _api_get(endpoint: str, params: dict | None = None):
    """Realiza una sola petición GET, sin reintentos ni exposición de credenciales.

    Raises:
        RuntimeError: Si falta la clave o la API no responde correctamente.
    """
    api_key = os.getenv("API_FOOTBALL_KEY", "").strip()
    if not api_key:
        detail = "No existe el archivo .env en la raíz del proyecto. " if not ENV_PATH.is_file() else ""
        raise RuntimeError(
            detail + "Falta la variable API_FOOTBALL_KEY. Configúrala en .env "
            "o en el entorno antes de comprobar la conexión."
        )

    try:
        response = requests.get(
            f"{BASE_URL}{endpoint}",
            headers={"x-apisports-key": api_key},
            params=params,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )
        response.raise_for_status()
    except requests.Timeout:
        raise RuntimeError("API-Football no respondió dentro del tiempo límite de 15 segundos.") from None
    except requests.ConnectionError:
        raise RuntimeError("No se pudo conectar con API-Football. Comprueba la conexión a Internet.") from None
    except requests.HTTPError:
        raise RuntimeError(
            f"API-Football devolvió un error HTTP {response.status_code}. "
            "Comprueba la configuración y el estado del servicio."
        ) from None
    except requests.RequestException:
        raise RuntimeError("No se pudo completar la petición a API-Football.") from None

    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"API-Football devolvió un código HTTP inesperado: {response.status_code}.")

    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError("API-Football devolvió una respuesta que no es JSON válido.") from None

    # La API también puede comunicar errores dentro de una respuesta HTTP 200.
    if isinstance(payload, dict) and payload.get("errors"):
        raise RuntimeError(
            "API-Football indicó un error en la respuesta. "
            "Comprueba la clave y los límites de tu cuenta."
        )
    return payload


def check_api_connection():
    """Consulta /status y devuelve su JSON sin mostrar credenciales."""
    return _api_get("/status")


def get_teams_by_league(league_id: int, season: int):
    """Devuelve el JSON de /teams para una liga y temporada (una petición)."""
    if type(league_id) is not int or league_id <= 0:
        raise ValueError("league_id debe ser un entero positivo.")
    if type(season) is not int or not 1000 <= season <= 9999:
        raise ValueError("season debe ser un año de cuatro cifras.")
    return _api_get("/teams", params={"league": league_id, "season": season})


def teams_to_dataframe(payload: dict) -> pd.DataFrame:
    """Convierte la respuesta de /teams en las seis columnas de equipos y sedes."""
    if not isinstance(payload, dict) or payload.get("errors"):
        raise RuntimeError("La respuesta de equipos es inválida o contiene errores.")
    entries = payload.get("response")
    if not isinstance(entries, list):
        raise RuntimeError("La respuesta de equipos no contiene una lista válida.")

    rows = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("team"), dict):
            raise RuntimeError("La respuesta contiene un equipo con formato inválido.")
        team = entry["team"]
        venue = entry.get("venue") or {}
        if not isinstance(venue, dict):
            raise RuntimeError("La respuesta contiene una sede con formato inválido.")
        rows.append({
            "team_id": team.get("id"),
            "team_name": team.get("name"),
            "country": team.get("country"),
            "founded": team.get("founded"),
            "venue_name": venue.get("name"),
            "venue_city": venue.get("city"),
        })
    return pd.DataFrame(rows, columns=TEAM_COLUMNS)


def get_fixtures_by_league(league_id: int, season: int):
    """Devuelve el JSON de /fixtures para una liga y temporada (una petición)."""
    if type(league_id) is not int or league_id <= 0:
        raise ValueError("league_id debe ser un entero positivo.")
    if type(season) is not int or not 1000 <= season <= 9999:
        raise ValueError("season debe ser un año de cuatro cifras.")
    return _api_get("/fixtures", params={"league": league_id, "season": season})


def _normalize_fixtures(frame: pd.DataFrame) -> pd.DataFrame:
    """Aplica los mismos tipos al JSON y al CSV; conserva los goles ausentes."""
    missing = set(FIXTURE_COLUMNS) - set(frame.columns)
    if missing:
        raise RuntimeError("Faltan columnas obligatorias en los datos de partidos.")
    frame = frame.loc[:, FIXTURE_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="raise")
    for column in ("fixture_id", "home_team_id", "away_team_id", "home_goals", "away_goals"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("Int64")
    return frame


def fixtures_to_dataframe(payload: dict) -> pd.DataFrame:
    """Devuelve una fila por partido, con fecha/hora UTC y estado abreviado."""
    if not isinstance(payload, dict) or payload.get("errors"):
        raise RuntimeError("La respuesta de partidos es inválida o contiene errores.")
    entries = payload.get("response")
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise RuntimeError("La respuesta de partidos no contiene una lista válida.")
    frame = pd.json_normalize(entries).reindex(columns=list(FIXTURE_FIELDS))
    return _normalize_fixtures(frame.rename(columns=FIXTURE_FIELDS))


def load_laliga_fixtures() -> pd.DataFrame:
    """Reutiliza el CSV local o consulta una vez /fixtures y lo guarda.

    Si el CSV existe pero es inválido, se informa del error sin consultar la API.
    """
    if FIXTURES_CSV_PATH.exists():
        print("Origen: CSV local; no se ha consultado la API.")
        return _normalize_fixtures(pd.read_csv(FIXTURES_CSV_PATH))

    frame = fixtures_to_dataframe(get_fixtures_by_league(LALIGA_ID, LALIGA_SEASON))
    if frame.empty:
        raise RuntimeError("No se obtuvieron partidos; no se ha guardado el CSV.")
    FIXTURES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(FIXTURES_CSV_PATH, index=False, encoding="utf-8")
    print("Origen: API-Football; una petición a /fixtures.")
    return frame


def print_fixtures_summary(frame: pd.DataFrame) -> None:
    """Informa de completitud y duplicados sin eliminar ni inventar datos."""
    finished = frame["status"].isin(["FT", "AET", "PEN"]).sum()
    duplicates = frame["fixture_id"].duplicated().sum()
    team_count = pd.concat([frame["home_team_id"], frame["away_team_id"]]).nunique()
    print(f"Total de partidos: {len(frame)}")
    print(f"Partidos finalizados (FT/AET/PEN): {finished}")
    print(f"fixture_id duplicados (filas adicionales): {duplicates}")
    print(f"Equipos diferentes: {team_count}")
    print("Valores nulos por columna:")
    print(frame.isna().sum().to_string())
    print("Primeras 5 filas (fechas en UTC):")
    print(frame.head(5).to_string(index=False))
    print(f"CSV: {FIXTURES_CSV_PATH.relative_to(ENV_PATH.parent).as_posix()}")


def get_fixture_player_stats(fixture_id: int):
    """Consulta una vez /fixtures/players, sin reintentos automáticos."""
    if type(fixture_id) is not int or fixture_id <= 0:
        raise ValueError("fixture_id debe ser un entero positivo.")
    return _api_get("/fixtures/players", params={"fixture": fixture_id})


def player_stats_to_dataframe(payload: dict, fixture_id: int) -> pd.DataFrame:
    """Una fila por jugador y partido, sin imputar nulos ni sumar estadísticas."""
    if not isinstance(payload, dict) or payload.get("errors"):
        raise RuntimeError("La respuesta de estadísticas de jugadores es inválida.")
    entries = payload.get("response")
    if not isinstance(entries, list):
        raise RuntimeError("La respuesta no contiene una lista de equipos.")
    rows = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("team"), dict):
            raise RuntimeError("Formato inválido de equipo en estadísticas de jugadores.")
        team = entry["team"]
        players = entry.get("players")
        if not isinstance(players, list):
            raise RuntimeError("La respuesta no contiene una lista válida de jugadores.")
        for item in players:
            if not isinstance(item, dict) or not isinstance(item.get("player"), dict):
                raise RuntimeError("Formato de jugador inválido.")
            statistics = item.get("statistics") or []
            if not isinstance(statistics, list) or len(statistics) > 1:
                raise RuntimeError("Se esperaba como máximo un bloque de estadísticas por jugador y partido.")
            stats = statistics[0] if statistics else {}
            if not isinstance(stats, dict):
                raise RuntimeError("Bloque de estadísticas inválido.")
            flat = pd.json_normalize([stats]).to_dict("records")[0] if stats else {}
            player = item["player"]
            rows.append({
                "fixture_id": fixture_id,
                "team_id": team.get("id"), "team_name": team.get("name"),
                "player_id": player.get("id"), "player_name": player.get("name"),
                **{column: flat.get(field) for field, column in PLAYER_STAT_FIELDS.items()},
            })
    frame = pd.DataFrame(rows, columns=PLAYER_STATS_COLUMNS)
    # Los valores ausentes permanecen NaN; los ceros y False se conservan.
    return frame.where(frame.notna(), float("nan"))


def build_sample_player_match_stats() -> pd.DataFrame:
    """Procesa los primeros cinco fixtures finalizados, con caché JSON por partido.

    Lee exclusivamente el CSV existente: nunca descarga fixtures ni consulta /status.
    Una caché inválida produce un error, sin volver a consultar ese fixture.
    """
    fixtures = _normalize_fixtures(pd.read_csv(FIXTURES_CSV_PATH))
    selected = fixtures.loc[fixtures["status"].isin(["FT", "AET", "PEN"]), "fixture_id"].drop_duplicates().head(5)
    if len(selected) != 5 or selected.isna().any():
        raise RuntimeError("Se necesitan cinco fixture_id válidos de partidos finalizados en el CSV.")
    PLAYER_STATS_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    requests_made = 0
    available_fields = set()
    for fixture_id in selected:
        fixture_id = int(fixture_id)
        path = PLAYER_STATS_DIR / f"{fixture_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            print(f"Fixture {fixture_id}: JSON local; sin petición.")
        else:
            requests_made += 1
            print(f"Fixture {fixture_id}: petición {requests_made}/5 a /fixtures/players.")
            payload = get_fixture_player_stats(fixture_id)
            # Guardar inmediatamente el JSON completo, antes de transformarlo.
            with path.open("x", encoding="utf-8") as output:
                json.dump(payload, output, ensure_ascii=False, indent=2)
        frame = player_stats_to_dataframe(payload, fixture_id)
        frames.append(frame)
        for entry in payload["response"]:
            for player in entry["players"]:
                for stats in player.get("statistics") or []:
                    available_fields.update(pd.json_normalize([stats]).columns)
        if frame.empty:
            print(f"Aviso: fixture {fixture_id} sin estadísticas de jugadores.")

    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(["fixture_id", "player_id"]).any():
        raise RuntimeError("Existen filas duplicadas por jugador y partido; se conservan los JSON para revisión.")
    PLAYER_STATS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(PLAYER_STATS_CSV_PATH, index=False, encoding="utf-8")
    print(f"Fixtures consultados realmente: {requests_made}")
    print(f"Fixtures procesados: {len(selected)}")
    print(f"Filas totales: {len(combined)}")
    print(f"Jugadores únicos: {combined['player_id'].nunique()}")
    print(f"Columnas: {list(combined.columns)}")
    print(f"Campos de estadísticas presentes en los JSON: {sorted(available_fields)}")
    print("Primeras 10 filas:")
    print(combined.head(10).to_string(index=False))
    print("Nulos por columna:")
    print(combined.isna().sum().to_string())
    print(f"CSV: {PLAYER_STATS_CSV_PATH.relative_to(ENV_PATH.parent).as_posix()}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--teams", action="store_true",
        help="Extraer equipos de LaLiga 2024/25 y guardar su CSV (una petición).",
    )
    actions.add_argument(
        "--fixtures", action="store_true",
        help="Reutilizar el CSV de partidos de LaLiga 2024/25 o extraerlo con una petición.",
    )
    actions.add_argument(
        "--sample-player-stats", action="store_true",
        help="Explorar jugadores de los primeros cinco partidos finalizados (máximo cinco peticiones).",
    )
    args = parser.parse_args()
    try:
        if args.sample_player_stats:
            build_sample_player_match_stats()
        elif args.fixtures:
            print_fixtures_summary(load_laliga_fixtures())
        elif args.teams:
            teams = teams_to_dataframe(get_teams_by_league(LALIGA_ID, LALIGA_SEASON))
            if teams.empty:
                raise RuntimeError("No se obtuvieron equipos; no se ha guardado el CSV.")
            TEAMS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            teams.to_csv(TEAMS_CSV_PATH, index=False, encoding="utf-8")
            print(f"Equipos obtenidos: {len(teams)} (LaLiga, temporada {LALIGA_SEASON}/25)")
            print(teams.head(5).to_string(index=False))
            print(f"Archivo guardado: {TEAMS_CSV_PATH.relative_to(ENV_PATH.parent).as_posix()}")
        else:
            check_api_connection()
            print("Conexión con API-Football correcta: /status respondió sin errores.")
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

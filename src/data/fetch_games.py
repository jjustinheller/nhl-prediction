import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# Base URL for the official public NHL Web API (no API key required)
BASE_URL = "https://api-web.nhle.com/v1"

# Folder where raw per-game JSON responses are cached so completed games
# are never downloaded twice
CACHE_DIR = Path("data/raw/cache")

# Final combined CSV output path expected by build_pregame_features()
OUTPUT_CSV = Path("data/raw/nhl_games.csv")


def fetch_json(url: str, session: requests.Session, sleep_sec: float = 0.15, max_retries: int = 5) -> dict:
    """
    Send a GET request to the NHL API and return the parsed JSON dictionary.
    Automatically retries with backoff if the server times out or stalls.
    """
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            time.sleep(sleep_sec)
            return resp.json()
        except requests.exceptions.RequestException as err:
            if attempt == max_retries:
                raise
            wait_sec = 2 * attempt
            print(f"Network hiccup on attempt {attempt}/{max_retries} ({err}). Retrying in {wait_sec}s...")
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to fetch {url}")


def parse_pp_fraction(val: str) -> tuple[int, int]:
    """
    Convert a power-play string from the NHL API (such as "1/6") into two
    integers: (power_play_goals, power_play_opportunities).
    """
    if not val or "/" not in str(val):
        return 0, 0
    goals_str, opps_str = str(val).split("/", 1)
    return int(goals_str), int(opps_str)


def extract_team_stats(right_rail_data: dict) -> dict:
    """
    Extract shots on goal and power-play numbers for both teams from a game's
    /gamecenter/{game_id}/right-rail JSON response.
    """
    stats_list = right_rail_data.get("teamGameStats", [])

    home_shots = 0
    away_shots = 0
    home_pp_goals = 0
    home_pp_opps = 0
    away_pp_goals = 0
    away_pp_opps = 0

    for item in stats_list:
        category = item.get("category")
        if category == "sog":
            home_shots = int(item.get("homeValue", 0))
            away_shots = int(item.get("awayValue", 0))
        elif category == "powerPlay":
            home_pp_goals, home_pp_opps = parse_pp_fraction(item.get("homeValue", "0/0"))
            away_pp_goals, away_pp_opps = parse_pp_fraction(item.get("awayValue", "0/0"))

    return {
        "home_shots": home_shots,
        "away_shots": away_shots,
        "home_pp_goals": home_pp_goals,
        "home_pp_opps": home_pp_opps,
        "away_pp_goals": away_pp_goals,
        "away_pp_opps": away_pp_opps,
    }


def get_default_season_ranges(today: date | None = None) -> list[tuple[date, date]]:
    """
    Build regular-season (start_date, end_date) windows from 2022-2023 up to
    the current date so the script stays up to date automatically.
    """
    if today is None:
        today = datetime.now(timezone.utc).date()

    # Known regular-season windows (start_date, official_end_date)
    all_seasons = [
        (date(2022, 10, 7), date(2023, 4, 15)),   # 2022-2023 regular season
        (date(2023, 10, 10), date(2024, 4, 19)),  # 2023-2024 regular season
        (date(2024, 10, 4), date(2025, 4, 18)),   # 2024-2025 regular season
        (date(2025, 10, 7), date(2026, 4, 17)),   # 2025-2026 regular season
        (date(2026, 9, 29), date(2027, 4, 10)),   # 2026-2027 regular season
    ]

    active_ranges: list[tuple[date, date]] = []
    for start_dt, end_dt in all_seasons:
        if start_dt > today:
            continue
        # Cap the ongoing season at today's date so we do not scan future months
        capped_end = min(end_dt, today)
        active_ranges.append((start_dt, capped_end))

    return active_ranges


def collect_schedule_games(start_date: date, end_date: date, session: requests.Session) -> list[dict]:
    """
    Walk through the NHL schedule endpoint week by week from start_date to end_date
    and collect basic metadata and final scores for all completed regular-season games.
    """
    games_by_id: dict[int, dict] = {}
    current = start_date

    while current <= end_date:
        url = f"{BASE_URL}/schedule/{current.isoformat()}"
        data = fetch_json(url, session)

        for day_block in data.get("gameWeek", []):
            game_date_str = day_block.get("date")
            if not game_date_str:
                continue

            game_date_obj = date.fromisoformat(game_date_str)
            if game_date_obj < start_date or game_date_obj > end_date:
                continue

            for game in day_block.get("games", []):
                # gameType 2 = regular season (1 = preseason, 3 = playoffs)
                if game.get("gameType") != 2:
                    continue

                # Only keep finished games ("OFF" or "FINAL"), skipping live or future games
                if game.get("gameState") not in ("OFF", "FINAL"):
                    continue

                game_id = int(game["id"])
                games_by_id[game_id] = {
                    "game_id": game_id,
                    "game_date": game_date_str,
                    "season": int(game["season"]),
                    "home_team": game["homeTeam"]["abbrev"],
                    "away_team": game["awayTeam"]["abbrev"],
                    "home_goals": int(game["homeTeam"]["score"]),
                    "away_goals": int(game["awayTeam"]["score"]),
                }

        next_str = data.get("nextStartDate")
        if next_str:
            next_date = date.fromisoformat(next_str)
            if next_date <= current:
                current = current + timedelta(days=7)
            else:
                current = next_date
        else:
            current = current + timedelta(days=7)

    return list(games_by_id.values())


def fetch_and_save_games(date_ranges: list[tuple[date, date]] | None = None) -> pd.DataFrame:
    """
    Main pipeline function:
      1. Uses get_default_season_ranges() automatically if no custom ranges are passed.
      2. Collects completed regular-season games across all season windows.
      3. Fetches (or loads from local cache) right-rail team stats for each game.
      4. Combines everything into a chronologically sorted DataFrame and saves to CSV.
    """
    if date_ranges is None:
        date_ranges = get_default_season_ranges()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    all_games: list[dict] = []

    for start_dt, end_dt in date_ranges:
        print(f"Fetching schedule from {start_dt} to {end_dt}...")
        season_games = collect_schedule_games(start_dt, end_dt, session)
        print(f"  Found {len(season_games)} completed regular-season games.")
        all_games.extend(season_games)

    rows: list[dict] = []
    total = len(all_games)

    for idx, game in enumerate(all_games, start=1):
        game_id = game["game_id"]
        cache_file = CACHE_DIR / f"{game_id}_right_rail.json"

        if cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as f:
                right_rail_data = json.load(f)
        else:
            url = f"{BASE_URL}/gamecenter/{game_id}/right-rail"
            right_rail_data = fetch_json(url, session)
            with cache_file.open("w", encoding="utf-8") as f:
                json.dump(right_rail_data, f)

        stats = extract_team_stats(right_rail_data)
        row = {**game, **stats}
        rows.append(row)

        if idx % 250 == 0 or idx == total:
            print(f"Processed {idx}/{total} games...")

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["game_id"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} total games to {OUTPUT_CSV}")
    return df


if __name__ == "__main__":
    fetch_and_save_games()
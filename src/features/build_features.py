import pandas as pd
import numpy as np


def build_pregame_features(games_df: pd.DataFrame, recent_window: int = 10) -> pd.DataFrame:
    """
    Build strictly leakage-free pre-game differential features.

    Expected input columns:
      game_id, game_date, season, home_team, away_team,
      home_goals, away_goals, home_shots, away_shots,
      home_pp_goals, home_pp_opps, away_pp_goals, away_pp_opps
    """
    df = games_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # Binary target: 1 if home team won, 0 otherwise
    df["home_win"] = (df["home_goals"] > df["away_goals"]).astype(int)

    # Create two rows per game (team perspective)
    home_rows = pd.DataFrame({
        "game_id": df["game_id"],
        "game_date": df["game_date"],
        "season": df["season"],
        "team": df["home_team"],
        "is_home": 1,
        "goals_for": df["home_goals"],
        "goals_against": df["away_goals"],
        "shots_for": df["home_shots"],
        "shots_against": df["away_shots"],
        "pp_goals": df["home_pp_goals"],
        "pp_opps": df["home_pp_opps"],
        "pk_goals_against": df["away_pp_goals"],
        "pk_opps": df["away_pp_opps"],
        "win": (df["home_goals"] > df["away_goals"]).astype(int),
    })

    away_rows = pd.DataFrame({
        "game_id": df["game_id"],
        "game_date": df["game_date"],
        "season": df["season"],
        "team": df["away_team"],
        "is_home": 0,
        "goals_for": df["away_goals"],
        "goals_against": df["home_goals"],
        "shots_for": df["away_shots"],
        "shots_against": df["home_shots"],
        "pp_goals": df["away_pp_goals"],
        "pp_opps": df["away_pp_opps"],
        "pk_goals_against": df["home_pp_goals"],
        "pk_opps": df["home_pp_opps"],
        "win": (df["away_goals"] > df["home_goals"]).astype(int),
    })

    team_games = pd.concat([home_rows, away_rows], ignore_index=True)
    team_games = team_games.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)

    # Rest days and back-to-back flag (computed from previous game date)
    prev_date = team_games.groupby("team")["game_date"].shift(1)
    team_games["rest_days"] = (team_games["game_date"] - prev_date).dt.days
    team_games["rest_days"] = team_games["rest_days"].fillna(7).clip(upper=7)
    team_games["back_to_back"] = (team_games["rest_days"] == 1).astype(int)

    # Compute expanding (season-to-date) and rolling features shifted by 1 game
    # so the current game is never included in its own pre-game stats.
    grouped_season = team_games.groupby(["team", "season"])

    team_games["games_played_prior"] = grouped_season.cumcount()

    for col in ["win", "goals_for", "goals_against", "shots_for", "shots_against"]:
        shifted_season = grouped_season[col].shift(1)
        team_games[f"season_{col}_avg"] = (
            shifted_season.groupby([team_games["team"], team_games["season"]])
            .expanding()
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

        shifted_all = team_games.groupby("team")[col].shift(1)
        team_games[f"recent_{col}_avg"] = (
            shifted_all.groupby(team_games["team"])
            .rolling(window=recent_window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    # Shooting percentage and save percentage (shifted cumulative totals)
    cum_gf = grouped_season["goals_for"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_sf = grouped_season["shots_for"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_ga = grouped_season["goals_against"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_sa = grouped_season["shots_against"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()

    team_games["season_shooting_pct"] = cum_gf / cum_sf.replace(0, np.nan)
    team_games["season_save_pct"] = 1.0 - (cum_ga / cum_sa.replace(0, np.nan))

    # Power play and penalty kill percentages (shifted cumulative totals)
    cum_ppg = grouped_season["pp_goals"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_ppo = grouped_season["pp_opps"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_pkga = grouped_season["pk_goals_against"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()
    cum_pko = grouped_season["pk_opps"].shift(1).groupby([team_games["team"], team_games["season"]]).cumsum()

    team_games["season_pp_pct"] = cum_ppg / cum_ppo.replace(0, np.nan)
    team_games["season_pk_pct"] = 1.0 - (cum_pkga / cum_pko.replace(0, np.nan))

    feature_cols = [
        "season_win_avg",
        "season_goals_for_avg",
        "season_goals_against_avg",
        "season_shots_for_avg",
        "season_shots_against_avg",
        "recent_win_avg",
        "recent_goals_for_avg",
        "recent_goals_against_avg",
        "recent_shots_for_avg",
        "recent_shots_against_avg",
        "season_shooting_pct",
        "season_save_pct",
        "season_pp_pct",
        "season_pk_pct",
        "rest_days",
        "back_to_back",
    ]

    # Split back into home and away pre-game snapshots
    home_feats = team_games[team_games["is_home"] == 1][["game_id"] + feature_cols].copy()
    away_feats = team_games[team_games["is_home"] == 0][["game_id"] + feature_cols].copy()

    merged = df[["game_id", "game_date", "season", "home_team", "away_team", "home_win"]].merge(
        home_feats, on="game_id", suffixes=("", "_home")
    ).merge(
        away_feats, on="game_id", suffixes=("_home", "_away")
    )

    # Create differential features (home minus away)
    out = merged[["game_id", "game_date", "season", "home_team", "away_team", "home_win"]].copy()
    for col in feature_cols:
        out[f"{col}_diff"] = merged[f"{col}_home"] - merged[f"{col}_away"]

    # Constant home advantage indicator (useful if you later randomize team orientation)
    out["home_advantage"] = 1.0

    # Drop very early season games where prior stats do not exist yet
    out = out.dropna().reset_index(drop=True)
    return out
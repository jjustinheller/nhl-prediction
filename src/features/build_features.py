import pandas as pd
import numpy as np

# Arizona moved to Utah, so treat them as one franchise for history
FRANCHISE = {"ARI": "UTA"}


def add_elo(df: pd.DataFrame, k: float = 6.0, home_adv: float = 35.0, carry: float = 0.7) -> pd.Series:
    """
    Pregame Elo difference (home - away) for games already in date order.
    Each rating is read BEFORE that game's result is used to update it.
    Ratings are pulled toward 1500 between seasons.
    """
    ratings: dict[str, float] = {}
    season = None
    diffs = []
    for g in df.itertuples():
        if g.season != season:
            ratings = {t: 1500 + carry * (r - 1500) for t, r in ratings.items()}
            season = g.season
        home = FRANCHISE.get(g.home_team, g.home_team)
        away = FRANCHISE.get(g.away_team, g.away_team)
        rh, ra = ratings.get(home, 1500.0), ratings.get(away, 1500.0)
        diffs.append(rh - ra)
        expected = 1 / (1 + 10 ** (-(rh - ra + home_adv) / 400))
        change = k * (int(g.home_goals > g.away_goals) - expected)
        ratings[home], ratings[away] = rh + change, ra - change
    return pd.Series(diffs, index=df.index)


def blend_with_last_season(team_games: pd.DataFrame, prior_games: int) -> None:
    """
    Blend each season-to-date stat with the team's final value from the season
    before. Last season counts as `prior_games` games, so it fades over time.
    """
    ratios = {
        "season_shooting_pct": ("goals_for", "shots_for", False),
        "season_save_pct": ("goals_against", "shots_against", True),
        "season_pp_pct": ("pp_goals", "pp_opps", False),
        "season_pk_pct": ("pk_goals_against", "pk_opps", True),
    }
    franchise = team_games["team"].replace(FRANCHISE)
    totals = team_games.groupby([franchise, team_games["season"]]).sum(numeric_only=True)
    counts = team_games.groupby([franchise, team_games["season"]]).size()

    last = {}
    for col in ["win", "goals_for", "goals_against", "shots_for", "shots_against"]:
        last[f"season_{col}_avg"] = totals[col] / counts
    for name, (num, den, invert) in ratios.items():
        value = totals[num] / totals[den]
        last[name] = 1 - value if invert else value

    # season ids look like 20232024, so the following season is +10001
    keys = pd.MultiIndex.from_arrays([franchise, team_games["season"] - 10001])
    n = team_games["games_played_prior"]
    for name, values in last.items():
        prior = pd.Series(values.reindex(keys).to_numpy(), index=team_games.index)
        current = team_games[name].fillna(prior)
        blended = (n * current + prior_games * prior) / (n + prior_games)
        team_games[name] = blended.fillna(team_games[name])


def build_pregame_features(
    games_df: pd.DataFrame,
    recent_window: int = 10,
    use_elo: bool = True,
    prior_games: int = 20,
) -> pd.DataFrame:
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

    if prior_games > 0:
        blend_with_last_season(team_games, prior_games)

    # Shot share and goal differential over the previous N games
    share = team_games["shots_for"] / (team_games["shots_for"] + team_games["shots_against"])
    goal_diff = team_games["goals_for"] - team_games["goals_against"]
    for name, values, window in [
        ("shot_share_10", share, 10),
        ("shot_share_25", share, 25),
        ("goal_diff_5", goal_diff, 5),
        ("goal_diff_25", goal_diff, 25),
    ]:
        team_games[name] = values.groupby(team_games["team"]).transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )

    # Schedule fatigue: games in the previous 6 days, and length of current road trip
    team_games["games_last_6_days"] = 0
    for _, group in team_games.groupby("team"):
        dates = group["game_date"].to_numpy()
        team_games.loc[group.index, "games_last_6_days"] = [
            int((dates[:i] >= dates[i] - np.timedelta64(6, "D")).sum())
            for i in range(len(dates))
        ]
    venue_block = (
        team_games["is_home"] != team_games.groupby("team")["is_home"].shift()
    ).cumsum()
    team_games["road_trip_length"] = np.where(
        team_games["is_home"] == 0, team_games.groupby(venue_block).cumcount() + 1, 0
    )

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
        "shot_share_10",
        "shot_share_25",
        "goal_diff_5",
        "goal_diff_25",
        "games_last_6_days",
        "road_trip_length",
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

    if use_elo:
        out["elo_diff"] = add_elo(df).set_axis(df["game_id"]).reindex(out["game_id"]).to_numpy()

    # Drop very early season games where prior stats do not exist yet
    out = out.dropna().reset_index(drop=True)
    return out
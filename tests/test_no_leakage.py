import pandas as pd
from src.features.build_features import build_pregame_features


def make_sample_games():
    return pd.DataFrame([
        {
            "game_id": 1, "game_date": "2024-10-01", "season": 2024,
            "home_team": "BOS", "away_team": "NYR",
            "home_goals": 3, "away_goals": 2, "home_shots": 30, "away_shots": 28,
            "home_pp_goals": 1, "home_pp_opps": 3, "away_pp_goals": 0, "away_pp_opps": 2,
        },
        {
            "game_id": 2, "game_date": "2024-10-05", "season": 2024,
            "home_team": "BOS", "away_team": "NYR",
            "home_goals": 4, "away_goals": 1, "home_shots": 35, "away_shots": 25,
            "home_pp_goals": 1, "home_pp_opps": 4, "away_pp_goals": 1, "away_pp_opps": 3,
        },
        {
            "game_id": 3, "game_date": "2024-10-10", "season": 2024,
            "home_team": "NYR", "away_team": "BOS",
            "home_goals": 2, "away_goals": 5, "home_shots": 22, "away_shots": 40,
            "home_pp_goals": 0, "home_pp_opps": 2, "away_pp_goals": 2, "away_pp_opps": 4,
        },
    ])


def test_no_future_data_used():
    df_original = make_sample_games()
    feats_original = build_pregame_features(df_original)

    # Corrupt the final game heavily
    df_modified = df_original.copy()
    df_modified.loc[df_modified["game_id"] == 3, "home_goals"] = 99
    df_modified.loc[df_modified["game_id"] == 3, "away_goals"] = 0
    df_modified.loc[df_modified["game_id"] == 3, "home_shots"] = 100

    feats_modified = build_pregame_features(df_modified)

    # Features for game_id 2 must be identical
    row_orig = feats_original[feats_original["game_id"] == 2].reset_index(drop=True)
    row_mod = feats_modified[feats_modified["game_id"] == 2].reset_index(drop=True)

    pd.testing.assert_frame_equal(row_orig, row_mod)

def test_game_does_not_use_its_own_result():
    original = make_sample_games()
    modified = original.copy()
    cols = ["home_goals", "away_goals", "home_shots", "home_pp_goals"]
    modified.loc[modified["game_id"] == 2, cols] = [0, 9, 99, 3]

    a = build_pregame_features(original)
    b = build_pregame_features(modified)

    pd.testing.assert_frame_equal(
        a[a["game_id"] == 2].drop(columns="home_win"),
        b[b["game_id"] == 2].drop(columns="home_win"),
    )

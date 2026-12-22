"""Walk-forward comparison of feature sets. 2026-27 is deliberately left out."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import build_pregame_features

VERSIONS = {
    "no_elo_no_blend": {"use_elo": False, "prior_games": 0},
    "elo": {"use_elo": True, "prior_games": 0},
    "blend": {"use_elo": False, "prior_games": 20},
    "elo_blend": {"use_elo": True, "prior_games": 20},
}
TEST_SEASONS = [20232024, 20242025, 20252026]
META = ["game_id", "game_date", "season", "home_team", "away_team", "home_win"]


def main() -> None:
    games = pd.read_csv("data/raw/nhl_games.csv")
    frames = {name: build_pregame_features(games, **kw) for name, kw in VERSIONS.items()}
    # Score every version on exactly the same games
    shared = set.intersection(*(set(f["game_id"]) for f in frames.values()))

    results = {}
    for name, frame in frames.items():
        frame = frame[frame["game_id"].isin(shared)]
        features = [c for c in frame.columns if c not in META]
        scores = {}
        for season in TEST_SEASONS:
            train, test = frame[frame["season"] < season], frame[frame["season"] == season]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
            model.fit(train[features], train["home_win"])
            scores[str(season)] = log_loss(test["home_win"], model.predict_proba(test[features])[:, 1])
        scores["mean"] = np.mean(list(scores.values()))
        results[name] = scores
    print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == "__main__":
    main()

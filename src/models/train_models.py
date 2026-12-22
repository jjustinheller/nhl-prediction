from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.features.build_features import build_pregame_features


RAW_CSV_PATH = Path("data/raw/nhl_games.csv")
MODELS_DIR = Path("models")

NON_FEATURE_COLS = {
    "game_id",
    "game_date",
    "season",
    "home_team",
    "away_team",
    "home_win",
    "home_goals",
    "away_goals",
    "goal_diff",
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in NON_FEATURE_COLS]


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_prob_clipped = np.clip(y_prob, 1e-6, 1 - 1e-6)
    y_pred = (y_prob_clipped >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "brier": float(brier_score_loss(y_true, y_prob_clipped)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_clipped)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def build_neural_net(input_dim: int) -> keras.Model:
    tf.keras.utils.set_random_seed(42)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3)),
            layers.Dropout(0.3),
            layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3)),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate() -> None:
    raw_df = pd.read_csv(RAW_CSV_PATH)
    feats_df = build_pregame_features(raw_df)

    feature_cols = get_feature_columns(feats_df)
    print(f"Using {len(feature_cols)} features: {feature_cols}\n")

    # Chronological season splits (zero data leakage)
    train_df = feats_df[feats_df["season"].isin([20222023, 20232024, 20242025])].copy()
    val_df = feats_df[feats_df["season"] == 20252026].copy()
    test_df = feats_df[feats_df["season"] == 20262027].copy()

    X_train, y_train = train_df[feature_cols].to_numpy(), train_df["home_win"].to_numpy()
    X_val, y_val = val_df[feature_cols].to_numpy(), val_df["home_win"].to_numpy()
    X_test, y_test = test_df[feature_cols].to_numpy(), test_df["home_win"].to_numpy()

    print(
        f"Split sizes -> Train: {len(train_df)} | Val (2025-26): {len(val_df)} | Test (2026-27): {len(test_df)}\n"
    )

    # 1-5: Scikit-Learn Models (Dummy, Linear, Single Tree, Bagged Trees, Boosted Trees)
    sklearn_models = {
        "1_Dummy_Prior": DummyClassifier(strategy="prior"),
        "2_Logistic_Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.01, max_iter=1000, random_state=42)),
            ]
        ),
        "3_Decision_Tree": DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=25,
            random_state=42,
        ),
        "4_Random_Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=-1,
        ),
        "5_Gradient_Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
    }

    val_results = {}
    test_results = {}
    trained_artifacts = {}

    for name, model in sklearn_models.items():
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        test_probs = model.predict_proba(X_test)[:, 1]

        val_results[name] = evaluate_predictions(y_val, val_probs)
        test_results[name] = evaluate_predictions(y_test, test_probs)
        trained_artifacts[name] = ("sklearn", model)

    # 6: Deep Learning Model (TensorFlow/Keras MLP)
    nn_scaler = StandardScaler()
    X_train_scaled = nn_scaler.fit_transform(X_train)
    X_val_scaled = nn_scaler.transform(X_val)
    X_test_scaled = nn_scaler.transform(X_test)

    nn_model = build_neural_net(input_dim=len(feature_cols))
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    nn_model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=100,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0,
    )

    nn_val_probs = nn_model.predict(X_val_scaled, verbose=0).ravel()
    nn_test_probs = nn_model.predict(X_test_scaled, verbose=0).ravel()

    val_results["6_Neural_Net_MLP"] = evaluate_predictions(y_val, nn_val_probs)
    test_results["6_Neural_Net_MLP"] = evaluate_predictions(y_test, nn_test_probs)
    trained_artifacts["6_Neural_Net_MLP"] = ("keras", (nn_scaler, nn_model))

    # Print Comparison Scoreboards
    print("=== VALIDATION SET (2025-2026 Season) ===")
    val_table = pd.DataFrame(val_results).T.sort_values("log_loss")
    print(val_table.round(4).to_string())

    print("\n=== HOLDOUT TEST SET (2026-2027 Season) ===")
    test_table = pd.DataFrame(test_results).T.sort_values("log_loss")
    print(test_table.round(4).to_string())

    # Save the best model based on validation log_loss
    best_model_name = val_table.index[0]
    print(f"\nBest model by validation log-loss: {best_model_name}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "best_model_name": best_model_name,
        "feature_cols": feature_cols,
        "val_metrics": val_results[best_model_name],
        "test_metrics": test_results[best_model_name],
    }

    model_type, artifact = trained_artifacts[best_model_name]
    metadata["model_type"] = model_type

    if model_type == "sklearn":
        joblib.dump(artifact, MODELS_DIR / "best_model.joblib")
    else:
        scaler_obj, keras_obj = artifact
        joblib.dump(scaler_obj, MODELS_DIR / "nn_scaler.joblib")
        keras_obj.save(MODELS_DIR / "best_nn_model.keras")

    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved best model and metadata to {MODELS_DIR}/")


if __name__ == "__main__":
    train_and_evaluate()
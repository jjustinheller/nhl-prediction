# NHL Pregame Win-Probability Model

End-to-end machine learning pipeline predicting NHL regular-season home win probabilities using leak-free pregame team differentials.

## Architecture
- **Ingestion:** Idempotent NHL API fetcher with local caching (`2022-2023` through `2026-2027` seasons).
- **Feature Engineering:** Pregame differential features (`home - away`), including Elo ratings, rolling form and schedule fatigue, with strict temporal shifting to prevent data leakage.
- **Validation Strategy:** Chronological season split:
  - Train: `2022-2023`, `2023-2024`, `2024-2025`
  - Validation: `2025-2026`
  - Holdout Test: `2026-2027`

## Experiment Log

### v1: Baseline Team Differentials (17 Features)

#### Validation Set (2025-2026 Season)
| Model | Log-Loss | Brier Score | ROC-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| 5_Gradient_Boosting | 0.6872 | 0.2471 | 0.5657 | 0.5348 |
| 4_Random_Forest | 0.6875 | 0.2472 | 0.5647 | 0.5472 |
| 2_Logistic_Regression | 0.6881 | 0.2475 | 0.5645 | 0.5356 |
| 6_Neural_Net_MLP | 0.6915 | 0.2491 | 0.5604 | 0.5433 |
| 1_Dummy_Prior | 0.6928 | 0.2498 | 0.5000 | 0.5232 |
| 3_Decision_Tree | 0.7051 | 0.2554 | 0.5448 | 0.5356 |

#### Holdout Test Set (2026-2027 Season)
| Model | Log-Loss | Brier Score | ROC-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| 6_Neural_Net_MLP | 0.6617 | 0.2350 | 0.6354 | 0.5881 |
| 2_Logistic_Regression | 0.6618 | 0.2352 | 0.6364 | 0.5647 |
| 4_Random_Forest | 0.6689 | 0.2385 | 0.6186 | 0.5647 |
| 5_Gradient_Boosting | 0.6732 | 0.2403 | 0.6083 | 0.5755 |
| 3_Decision_Tree | 0.6848 | 0.2460 | 0.6033 | 0.5558 |
| 1_Dummy_Prior | 0.6931 | 0.2500 | 0.5000 | 0.5216 |

**Key Takeaway (v1):** Every trained model beat the zero-feature Dummy Prior (`0.6931` test log-loss). Smooth regularized models (`Neural_Net_MLP` at `0.6617` and `Logistic_Regression` at `0.6618`) generalized better out-of-sample than tree ensembles.

### v2: Elo, Last-Season Blending, Form and Schedule (24 Features)

Changes from v1:
- Elo rating difference, updated after each game and regressed toward the mean between seasons
- Season-to-date stats blended with the previous season (weighted as 20 games)
- Shot share (10 and 25 games) and goal differential (5 and 25 games)
- Games in the previous 6 days and road trip length
- Stronger logistic regression regularization (`C` from 0.1 to 0.01)

Both feature counts include a constant `home_advantage` column.

#### Validation Set (2025-2026 Season)
| Model | Log-Loss | Brier Score | ROC-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| 4_Random_Forest | 0.6874 | 0.2472 | 0.5654 | 0.5427 |
| 2_Logistic_Regression | 0.6888 | 0.2478 | 0.5665 | 0.5419 |
| 5_Gradient_Boosting | 0.6889 | 0.2479 | 0.5613 | 0.5267 |
| 6_Neural_Net_MLP | 0.6925 | 0.2495 | 0.5607 | 0.5396 |
| 1_Dummy_Prior | 0.6929 | 0.2499 | 0.5000 | 0.5221 |
| 3_Decision_Tree | 0.7124 | 0.2579 | 0.5481 | 0.5351 |

#### Holdout Test Set (2026-2027 Season, partial)
| Model | Log-Loss | Brier Score | ROC-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| 2_Logistic_Regression | 0.6560 | 0.2322 | 0.6566 | 0.6163 |
| 6_Neural_Net_MLP | 0.6580 | 0.2331 | 0.6494 | 0.5959 |
| 4_Random_Forest | 0.6631 | 0.2354 | 0.6401 | 0.5976 |
| 5_Gradient_Boosting | 0.6646 | 0.2361 | 0.6357 | 0.5976 |
| 3_Decision_Tree | 0.6731 | 0.2399 | 0.6253 | 0.5823 |
| 1_Dummy_Prior | 0.6933 | 0.2501 | 0.5000 | 0.5195 |

v1 and v2 tables are not scored on exactly the same games: v2 keeps more early-season games.

#### Walk-Forward Comparison (Logistic Regression, mean log-loss, 2023-2026)
Each season is predicted using only earlier seasons, on the same games for both versions.

| Version | Mean Log-Loss |
| :--- | :---: |
| v1 | 0.6736 |
| v2 | 0.6693 |

Features and `C` were chosen using these seasons, so the v2 figure is likely somewhat optimistic.

**Key Takeaway (v2):** Walk-forward log-loss improved modestly, but 2025-2026 validation was essentially unchanged. The new form and schedule features added very little; most of the walk-forward gain came from stronger regularization and the Elo and blending changes. The better holdout scores come from a partial season and are not strong evidence on their own.

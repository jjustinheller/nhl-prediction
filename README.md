# NHL Pregame Win-Probability Model

End-to-end machine learning pipeline predicting NHL regular-season home win probabilities using leak-free pregame team differentials.

## Architecture
- **Ingestion:** Idempotent NHL API fetcher with local caching (`2022-2023` through `2026-2027` seasons).
- **Feature Engineering:** 23 rolling pregame differential features (`home - away`) with strict temporal shifting to prevent data leakage.
- **Validation Strategy:** Chronological season split:
  - Train: `2022-2023`, `2023-2024`, `2024-2025`
  - Validation: `2025-2026`
  - Holdout Test: `2026-2027`

## Experiment Log

### v1: Baseline Team Differentials (23 Features)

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

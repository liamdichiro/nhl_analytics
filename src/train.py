import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier as HGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import FEATURES_PATH, MODELS_DIR, TEST_PREDICTIONS_PATH

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

# ---------------------------------------------------------------------------
# Feature Definitions
# Strictly exclude player identifiers (shooterPlayerId, shooterName) and
# external predictions (xGoal) so the model learns purely from shot physics
# and game context without data leakage.
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "shot_distance",          # Straight-line feet to center of net (89, 0)
    "shot_angle",             # Degrees off center line (0° = straight on, 90° = goal line)
    "is_behind_goal_line",    # 1 if shot originated behind x = 89 ft (wraparounds/banks)
    "is_slot",                # 1 if inside high-danger inner slot (<=25 ft, <=35°)
    "shooting_skaters",       # Number of skaters on ice for shooting team
    "defending_skaters",      # Number of skaters on ice for defending team
    "skater_diff",            # Manpower advantage (+1 = PP, 0 = even, -1 = SH)
    "is_empty_net",           # 1 if defending goalie is pulled
    "score_diff",             # Shooting team goals minus defending team goals
    "prior_event_distance",   # Feet puck traveled between prior event and shot
    "implied_puck_speed",     # Feet/second puck speed since prior event
    "time_since_last_event",  # Seconds elapsed since prior play-by-play event
    "time_since_faceoff",     # Seconds elapsed since most recent faceoff
    "offWing",                # 1 if shooter fired from their off-wing
    "shotRebound",            # 1 if shot occurred immediately after a prior shot/save
    "shotRush",               # 1 if shot came rapidly off a neutral-zone transition
]

CATEGORICAL_FEATURES = [
    "shotType",               # WRIST, SNAP, SLAP, TIP, BACK, WRAP, DEFL
    "lastEventCategory",      # Event immediately preceding the shot (SHOT, FAC, GIVE, etc.)
]


def build_pipelines() -> dict[str, Pipeline]:
    """Builds the linear benchmark and three GBDT candidate pipelines.

    Wrapping preprocessing inside a Scikit-Learn Pipeline ensures that
    StandardScaler and OneHotEncoder are fit strictly on each training fold
    during cross-validation, eliminating any risk of temporal data leakage.
    """
    # Linear models require continuous features to be zero-mean/unit-variance
    # so large-scale features (e.g., distance up to 100 ft) do not dominate
    # binary 0/1 flags (e.g., shotRebound).
    logistic_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    # Decision trees are invariant to monotonic feature scaling, so numeric
    # features pass through unchanged while categoricals are one-hot encoded
    # into dense arrays compatible with HistGB, XGBoost, and CatBoost.
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    pipelines: dict[str, Pipeline] = {
        # Interpretable linear baseline to establish a minimum performance floor
        "LogReg": Pipeline(
            [
                ("prep", logistic_preprocessor),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        # Candidate 1: Scikit-Learn's native LightGBM-style leaf-wise GBDT
        "HistGB": Pipeline(
            [
                ("prep", tree_preprocessor),
                (
                    "clf",
                    HGBClassifier(
                        max_iter=300,          # Number of boosting trees
                        learning_rate=0.05,    # Shrinkage step size per tree
                        max_leaf_nodes=31,     # Controls tree complexity per iteration
                        min_samples_leaf=50,   # Regularizes against noisy micro-pockets
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    # Candidate 2: Depth-wise GBDT with row/column subsampling (active when xgboost is installed)
    if XGBClassifier is not None:
        pipelines["XGBoost"] = Pipeline(
            [
                ("prep", tree_preprocessor),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,           # Comparable capacity to 31 leaf nodes
                        min_child_weight=50,   # Prevents overfitting to rare shot spots
                        subsample=0.8,         # Row subsampling per tree
                        colsample_bytree=0.8,  # Feature subsampling per tree
                        eval_metric="logloss",
                        n_jobs=-1,             # Parallelize across all CPU cores
                        random_state=42,
                    ),
                ),
            ]
        )

    # Candidate 3: Symmetric (oblivious) trees with strong out-of-the-box calibration
    if CatBoostClassifier is not None:
        pipelines["CatBoost"] = Pipeline(
            [
                ("prep", tree_preprocessor),
                (
                    "clf",
                    CatBoostClassifier(
                        iterations=300,
                        learning_rate=0.05,
                        depth=6,
                        loss_function="Logloss",
                        verbose=0,             # Suppress per-iteration training logs
                        random_seed=42,
                    ),
                ),
            ]
        )

    return pipelines


def main() -> None:
    # 1. Load the feature-engineered shot dataset generated by src/features.py
    print(f"Loading engineered features from {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    seasons = sorted(df["season"].unique())

    # Reserve the newest season as an untouched out-of-sample holdout test set;
    # use all earlier seasons for expanding-window cross-validation.
    test_season = max(seasons)
    cv_seasons = [s for s in seasons if s < test_season]

    print(f"\nRunning expanding-window time-series CV across seasons {cv_seasons}...")
    pipelines = build_pipelines()
    results = []

    # 2. Benchmark each candidate model across chronological expanding folds
    for name, model in pipelines.items():
        fold_losses, fold_briers, fold_aucs = [], [], []
        start_time = time.perf_counter()

        # Example progression across [2021..2025]:
        # Fold 1: Train [2021]           -> Validate [2022]
        # Fold 2: Train [2021, 2022]     -> Validate [2023]
        # Fold 3: Train [2021..2023]     -> Validate [2024]
        # Fold 4: Train [2021..2024]     -> Validate [2025]
        for i in range(1, len(cv_seasons)):
            train_seasons = cv_seasons[:i]
            val_season = cv_seasons[i]

            train_mask = df["season"].isin(train_seasons)
            val_mask = df["season"] == val_season

            # Calling .fit() resets the pipeline and learns scaling/encoding
            # strictly from the past training seasons in this fold.
            model.fit(df.loc[train_mask, feature_cols], df.loc[train_mask, "goal"])

            # Extract column 1 (probability that goal == 1, i.e., xG)
            val_probs = model.predict_proba(df.loc[val_mask, feature_cols])[:, 1]

            # Record probability calibration (Log Loss, Brier) and discrimination (ROC-AUC)
            fold_losses.append(log_loss(df.loc[val_mask, "goal"], val_probs))
            fold_briers.append(brier_score_loss(df.loc[val_mask, "goal"], val_probs))
            fold_aucs.append(roc_auc_score(df.loc[val_mask, "goal"], val_probs))

        elapsed = time.perf_counter() - start_time
        results.append(
            {
                "Model": name,
                "CV_LogLoss": np.mean(fold_losses),
                "CV_Brier": np.mean(fold_briers),
                "CV_ROC_AUC": np.mean(fold_aucs),
                "CV_Time_Sec": elapsed,
            }
        )

    # 3. Rank candidates by mean CV Log Loss (lower = better probability calibration)
    results_df = pd.DataFrame(results).sort_values("CV_LogLoss").reset_index(drop=True)
    print("\n=== Expanding-Window Cross-Validation Benchmark ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # Automatically select the top-performing model from CV without peeking at test data
    best_model_name = results_df.loc[0, "Model"]
    print(f"\nChampion Model Selected: {best_model_name} (Lowest Mean CV LogLoss)")

    # 4. Fit a fresh instance of the champion model on all pre-test seasons
    #    and generate true out-of-sample xG predictions on the holdout season.
    final_model = build_pipelines()[best_model_name]
    train_df = df[df["season"] < test_season]
    test_df = df[df["season"] == test_season].copy()

    final_model.fit(train_df[feature_cols], train_df["goal"])
    test_df["xg"] = final_model.predict_proba(test_df[feature_cols])[:, 1]

    # Evaluate final holdout calibration and check total xG vs. actual goals
    test_loss = log_loss(test_df["goal"], test_df["xg"])
    test_brier = brier_score_loss(test_df["goal"], test_df["xg"])
    test_auc = roc_auc_score(test_df["goal"], test_df["xg"])

    print(f"\n=== Holdout {test_season} Test Evaluation ({best_model_name}) ===")
    print(f"Test LogLoss: {test_loss:.5f} | Test Brier: {test_brier:.5f} | Test ROC-AUC: {test_auc:.5f}")
    print(f"Total Actual Goals ({test_season}): {test_df['goal'].sum():,} | Total Expected Goals (xG): {test_df['xg'].sum():,.1f}")

    # 5. Persist the self-contained Pipeline artifact and holdout predictions
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "xg_model.joblib"
    joblib.dump(final_model, model_path)
    test_df.to_parquet(TEST_PREDICTIONS_PATH, index=False)

    print(f"\nSaved champion model ({best_model_name}) to {model_path}")
    print(f"Saved {len(test_df):,} test predictions to {TEST_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
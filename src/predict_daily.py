import joblib
import pandas as pd
from src.config import FEATURES_PATH, MODELS_DIR, TEST_PREDICTIONS_PATH, TEAM_RANKINGS_PATH, PP_TEAM_RANKINGS_PATH
from src.evaluate_team import compute_team_metrics, compute_pp_team_metrics
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Every day fetch data and get new stats from last night. Predict new HistGB model from this.
def score_latest_season() -> None:
    model_path = MODELS_DIR / "xg_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run python -m src.train first.")

    print(f"Loading features from {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)

    test_season = df["season"].max()
    test_df = df[df["season"] == test_season].copy()

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    model = joblib.load(model_path)

    print(f"Scoring {len(test_df):,} shots for season {test_season}...")
    test_df["xg"] = model.predict_proba(test_df[feature_cols])[:, 1]
    test_df.to_parquet(TEST_PREDICTIONS_PATH, index=False)
    print(f"Saved updated predictions to {TEST_PREDICTIONS_PATH}")

    # Compute and export team rankings and power play team metrics
    print("Computing team rankings and power play metrics...")
    team_rankings = compute_team_metrics(test_df)
    pp_team_rankings = compute_pp_team_metrics(test_df)

    TEAM_RANKINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    team_rankings.to_csv(TEAM_RANKINGS_PATH, index=False, encoding="utf-8-sig")
    pp_team_rankings.to_csv(PP_TEAM_RANKINGS_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved team rankings to {TEAM_RANKINGS_PATH} and PP metrics to {PP_TEAM_RANKINGS_PATH}")


if __name__ == "__main__":
    score_latest_season()
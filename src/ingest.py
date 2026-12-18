import glob
import pandas as pd
from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CLEAN_SHOTS_PATH,
    RAW_COLUMNS,
    VALID_EVENTS,
)


def load_and_clean_shots() -> pd.DataFrame:
    csv_files = sorted(glob.glob(str(RAW_DATA_DIR / "shots_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No 'shots_*.csv' files found in {RAW_DATA_DIR}. "
            "Make sure your extracted MoneyPuck shot CSVs are placed there."
        )

    dfs = []
    for file_path in csv_files:
        print(f"Loading {file_path}...")
        df = pd.read_csv(file_path, usecols=RAW_COLUMNS)
        dfs.append(df)

    shots = pd.concat(dfs, ignore_index=True)

    # 1. Keep strictly unblocked shot attempts (GOAL, SHOT, MISS)
    shots = shots[shots["event"].isin(VALID_EVENTS)].copy()

    # 2. Drop rows missing essential coordinates, shot type, or shooter ID
    shots = shots.dropna(
        subset=["xCordAdjusted", "yCordAdjusted", "shotType", "shooterPlayerId"]
    )
    shots["shooterPlayerId"] = shots["shooterPlayerId"].astype(int)
    
    # Clean goalie ID if present (handle empty nets where goalieIdForShot might be NaN/0)
    if "goalieIdForShot" in shots.columns:
        shots["goalieIdForShot"] = pd.to_numeric(shots["goalieIdForShot"], errors="coerce")

    # 3. Mirror coordinates so all shots attack the +89 ft net
    needs_flip = shots["xCordAdjusted"] < 0
    shots["x_norm"] = shots["xCordAdjusted"].where(~needs_flip, -shots["xCordAdjusted"])
    shots["y_norm"] = shots["yCordAdjusted"].where(~needs_flip, -shots["yCordAdjusted"])

    # Mirror prior-event coordinates using the same shot orientation
    shots["last_x_norm"] = shots["lastEventxCord_adjusted"].where(
        ~needs_flip, -shots["lastEventxCord_adjusted"]
    )
    shots["last_y_norm"] = shots["lastEventyCord_adjusted"].where(
        ~needs_flip, -shots["lastEventyCord_adjusted"]
    )

    # 4. Sort chronologically for leak-free time-series cross-validation    
    shots = shots.sort_values(
        by=["season", "game_id", "period", "time", "shotID"]
    ).reset_index(drop=True)

    return shots


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    shots = load_and_clean_shots()
    shots.to_parquet(CLEAN_SHOTS_PATH, index=False)

    print(f"\nSaved {len(shots):,} cleaned shots to {CLEAN_SHOTS_PATH}")
    print(f"Seasons included: {sorted(shots['season'].unique().tolist())}")
    print(f"Baseline goal rate: {shots['goal'].mean():.2%}")


if __name__ == "__main__":
    main()
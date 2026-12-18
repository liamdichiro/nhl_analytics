from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from src.config import PROCESSED_DATA_DIR

NAME_CACHE_PATH = PROCESSED_DATA_DIR / "player_name_cache.json"

NHL_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json",
}


def _fetch_nhl_player_name(player_id: int) -> tuple[int, str | None]:
    """Fetches the official UTF-8 player name from the NHL Web API."""
    url = f"https://api-web.nhle.com/v1/player/{player_id}/landing"
    try:
        resp = requests.get(url, headers=NHL_HEADERS, timeout=8)
        if resp.status_code == 200 and resp.text.strip():
            data = resp.json()
            first = data.get("firstName", {}).get("default", "").strip()
            last = data.get("lastName", {}).get("default", "").strip()
            if first and last:
                return player_id, f"{first} {last}"
    except (requests.RequestException, ValueError):
        pass
    return player_id, None


def restore_accented_names(df: pd.DataFrame, id_col: str = "shooterPlayerId", name_col: str = "shooterName") -> pd.DataFrame:
    """Replaces stripped ASCII names in MoneyPuck logs with official NHL UTF-8 names."""
    cache: dict[str, str] = {}
    if NAME_CACHE_PATH.exists():
        cache = json.loads(NAME_CACHE_PATH.read_text(encoding="utf-8"))

    # Cast IDs to clean integers so NHL API URLs resolve
    clean_ids = df[id_col].dropna().astype(int)
    unique_ids = clean_ids.unique().tolist()
    missing_ids = [pid for pid in unique_ids if str(pid) not in cache]

    if missing_ids:
        print(f"Fetching official NHL names for {len(missing_ids)} players (cached for future runs)...")
        with ThreadPoolExecutor(max_workers=12) as pool:
            for pid, official_name in pool.map(_fetch_nhl_player_name, missing_ids):
                if official_name:
                    cache[str(pid)] = official_name

        NAME_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        NAME_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    df[name_col] = (
        df[id_col].astype(int).astype(str).map(cache).fillna(df[name_col])
    )
    return df

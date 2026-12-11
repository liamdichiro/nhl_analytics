import io
import zipfile
import requests
from src.config import RAW_DATA_DIR

MONEYPUCK_2026_URL = "https://peter-tanner.com/moneypuck/downloads/shots_2026.zip"
HEADERS = {"User-Agent": "hockey-xg-portfolio-pipeline/1.0 (educational/non-commercial)"}


def download_latest_season() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading latest 2026 shot data from {MONEYPUCK_2026_URL}...")

    response = requests.get(MONEYPUCK_2026_URL, headers=HEADERS, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(RAW_DATA_DIR)

    print(f"Successfully extracted updated shots_2026.csv into {RAW_DATA_DIR}")


if __name__ == "__main__":
    download_latest_season()
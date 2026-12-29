"""Automated Dataset Downloader for E-Commerce Demand Forecasting."""

import os
import urllib.request
import zipfile
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ZIP_PATH = os.path.join(DATA_DIR, "online_retail.zip")
UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def download_data() -> bool:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(os.path.join(DATA_DIR, "Online Retail.xlsx")):
        print("Dataset already downloaded and extracted.")
        return True

    print(f"Downloading dataset from {UCI_URL} ...")
    try:
        req = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(ZIP_PATH, "wb") as f:
            f.write(resp.read())
        
        if zipfile.is_zipfile(ZIP_PATH):
            with zipfile.ZipFile(ZIP_PATH, "r") as z:
                z.extractall(DATA_DIR)
        print("Dataset downloaded and extracted successfully!")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False


if __name__ == "__main__":
    success = download_data()
    sys.exit(0 if success else 1)


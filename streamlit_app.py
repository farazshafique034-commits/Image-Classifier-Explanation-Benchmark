"""ICEB - Streamlit Cloud Entrypoint."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path[:0] = [
    str(ROOT),
    str(ROOT / "src")
]

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["HF_HUB_OFFLINE"] = "0"

from app.ICEB import main

if __name__ == "__main__":
    main()

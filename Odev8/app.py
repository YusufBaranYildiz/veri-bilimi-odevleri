"""Moda Butiği Streamlit uygulaması."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from fashion_ui import run_fashion_app  # noqa: E402

run_fashion_app()

# Vercel serverless entry - wahi FastAPI app chalata hai
import os
import sys

os.environ.setdefault("NEXA_SEMANTIC", "0")
os.environ.setdefault("NEXA_SEMANTIC_MODEL", "0")
os.environ.setdefault("NEXA_PREWARM", "0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app, load_index  # noqa: E402

load_index()

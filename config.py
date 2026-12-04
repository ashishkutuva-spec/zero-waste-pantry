"""Central configuration and canonical unit definitions for Zero Waste Pantry Engine."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(os.environ.get("PANTRY_DB_PATH", str(BASE_DIR / "pantry.db")))
DEMO_DB_PATH = BASE_DIR / "demo_pantry.db"
RECIPES_PATH = BASE_DIR / "data" / "recipes.json"

EXPIRY_SOON_DAYS = 3

# One canonical unit per ingredient for v1 to keep stock math exact offline.
CANONICAL_UNITS: dict[str, str] = {
    "spinach": "g",
    "eggs": "pcs",
    "milk": "ml",
    "tomato": "pcs",
    "rice": "g",
    "cheese": "g",
    "onion": "pcs",
    "garlic": "pcs",
    "bread": "slices",
    "butter": "g",
}


def normalize_ingredient(name: str) -> str:
    """Normalize an ingredient name for consistent lookup and grouping."""
    return " ".join(name.strip().lower().split())


def normalize_unit(unit: str) -> str:
    """Normalize a measurement unit string."""
    return unit.strip().lower()

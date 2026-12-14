"""Central configuration and canonical unit definitions for Zero Waste Pantry Engine."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(os.environ.get("PANTRY_DB_PATH", str(BASE_DIR / "pantry.db")))
DEMO_DB_PATH = BASE_DIR / "demo_pantry.db"
RECIPES_PATH = BASE_DIR / "data" / "recipes.json"

EXPIRY_SOON_DAYS = 3

# Established units for the original catalog ingredients.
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

PREFERRED_UNITS = {
    "carrot": "g", "capsicum": "g", "moong dal": "g", "paneer": "g",
    "poha": "g", "potato": "g", "peas": "g", "chocolate": "g", "zucchini": "g",
}

INGREDIENT_ALIASES = {
    "egg": "eggs",
    "tomatoes": "tomato",
    "onions": "onion",
    "potatoes": "potato",
    "carrots": "carrot",
    "bell pepper": "capsicum",
    "flattened rice": "poha",
    "chocalate": "chocolate",
    "courgette": "zucchini",
}

UNIT_ALIASES = {
    "piece": "pcs", "pieces": "pcs", "pc": "pcs",
    "gram": "g", "grams": "g", "kilogram": "kg", "kilograms": "kg",
    "millilitre": "ml", "millilitres": "ml", "milliliter": "ml", "milliliters": "ml",
    "litre": "l", "litres": "l", "liter": "l", "liters": "l",
    "slice": "slices",
}

_UNIT_SCALES = {
    "g": ("mass", 1.0), "kg": ("mass", 1000.0),
    "ml": ("volume", 1.0), "l": ("volume", 1000.0),
}


def normalize_ingredient(name: str) -> str:
    """Normalize an ingredient name for consistent lookup and grouping."""
    key = " ".join(name.strip().lower().split())
    return INGREDIENT_ALIASES.get(key, key)


def normalize_unit(unit: str) -> str:
    """Normalize a measurement unit string."""
    key = unit.strip().lower()
    return UNIT_ALIASES.get(key, key)


def unit_conversion(source: str, target: str) -> float | None:
    """Return the multiplier between normalized units in the same family."""
    if source == target:
        return 1.0
    source_scale = _UNIT_SCALES.get(source)
    target_scale = _UNIT_SCALES.get(target)
    if source_scale and target_scale and source_scale[0] == target_scale[0]:
        return source_scale[1] / target_scale[1]
    return None

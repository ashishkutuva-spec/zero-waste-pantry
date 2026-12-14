"""Immutable and structured dataclasses for pantry batches, recipes, and allocations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class PantryBatch:
    """Represents one stored batch of an ingredient with its own expiry date."""

    id: int
    ingredient: str
    quantity: float
    unit: str
    expiry_date: date
    created_at: str


@dataclass(frozen=True)
class RecipeIngredient:
    """Represents one ingredient requirement inside a recipe."""

    ingredient: str
    quantity: float
    unit: str


@dataclass(frozen=True)
class Recipe:
    """Represents a curated offline recipe loaded from JSON."""

    id: str
    name: str
    instructions: str
    ingredients: tuple[RecipeIngredient, ...]
    steps: tuple[str, ...] = ()
    servings: int | None = None
    cook_minutes: int | None = None


@dataclass(frozen=True)
class BatchDeduction:
    """Represents the exact quantity to deduct from a specific pantry batch."""

    batch_id: int
    ingredient: str
    amount: float
    unit: str
    expiry_date: date


@dataclass(frozen=True)
class IngredientShortage:
    """Represents the missing amount of an ingredient for an uncookable recipe."""

    ingredient: str
    needed: float
    available: float
    missing: float
    unit: str


@dataclass(frozen=True)
class RecipeEvaluation:
    """Result of matching a recipe against eligible (non-expired) pantry batches."""

    recipe: Recipe
    cookable: bool
    deductions: tuple[BatchDeduction, ...]
    shortages: tuple[IngredientShortage, ...]
    urgent_ingredient_count: int
    earliest_urgent_expiry: date | None
    reason: str

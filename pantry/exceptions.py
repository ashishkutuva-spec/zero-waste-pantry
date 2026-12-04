"""Custom domain exceptions for Zero Waste Pantry Engine."""

from __future__ import annotations


class PantryError(Exception):
    """Base exception for all domain errors in the pantry engine."""


class InvalidIngredientError(PantryError):
    """Raised when an ingredient name is empty or invalid."""


class InvalidQuantityError(PantryError):
    """Raised when a batch or recipe quantity is non-numeric or not strictly positive."""


class InvalidDateError(PantryError):
    """Raised when an expiry date cannot be parsed as YYYY-MM-DD."""


class UnitMismatchError(PantryError):
    """Raised when a unit does not match the ingredient's canonical unit."""


class BatchNotFoundError(PantryError):
    """Raised when a requested pantry batch ID does not exist."""


class RecipeNotFoundError(PantryError):
    """Raised when a requested recipe ID does not exist."""


class InsufficientStockError(PantryError):
    """Raised when usable (non-expired) stock is insufficient to cook a recipe."""


class InventoryBusyError(PantryError):
    """Raised when another inventory transaction holds the write lock."""


class RecipeAlreadyCookedError(PantryError):
    """Raised when a custom recipe submission has already been recorded."""

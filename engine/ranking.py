"""Abstract and concrete recipe-ranking strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import Sequence

from engine.allocator import plan_recipe_allocations
from pantry.models import PantryBatch, Recipe, RecipeEvaluation


class RecipeRanker(ABC):
    """Abstract base class defining the contract for ranking evaluated recipes."""

    @abstractmethod
    def rank(
        self,
        evaluations: Sequence[RecipeEvaluation],
        reference_date: date,
    ) -> list[RecipeEvaluation]:
        """Return evaluated recipes ordered according to the ranking policy."""


class ExpiryFirstRanker(RecipeRanker):
    """Prioritize recipes consuming the most distinct expiring-soon ingredients."""

    def rank(
        self,
        evaluations: Sequence[RecipeEvaluation],
        reference_date: date,
    ) -> list[RecipeEvaluation]:
        """Sort cookable recipes by urgent ingredient count, earliest urgent expiry, then name."""
        cookable = [item for item in evaluations if item.cookable]
        return sorted(
            cookable,
            key=lambda ev: (
                -ev.urgent_ingredient_count,
                ev.earliest_urgent_expiry or date.max,
                ev.recipe.name.lower(),
            ),
        )

    def evaluate_all(
        self,
        recipes: Sequence[Recipe],
        batches: Sequence[PantryBatch],
        reference_date: date,
    ) -> tuple[list[RecipeEvaluation], list[RecipeEvaluation]]:
        """Return (ranked_cookable, uncookable_sorted_by_fewest_shortages)."""
        evaluations = [
            plan_recipe_allocations(recipe, batches, reference_date)
            for recipe in recipes
        ]
        cookable_ranked = self.rank(evaluations, reference_date)
        uncookable = sorted(
            [item for item in evaluations if not item.cookable],
            key=lambda ev: (len(ev.shortages), ev.recipe.name.lower()),
        )
        return cookable_ranked, uncookable

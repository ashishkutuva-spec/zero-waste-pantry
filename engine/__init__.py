"""Recommendation engine package: expiry classification, allocation, and ranking."""

from engine.allocator import cook_recipe, iter_eligible_batches, plan_recipe_allocations
from engine.custom_chef import (
    PREFERENCE_OPTIONS,
    CustomRecipeResult,
    generate_custom_recipe,
    synthesize_offline_recipe,
)
from engine.expiry import ExpiryStatus, classify_expiry, expiry_phrase, is_urgent
from engine.ranking import ExpiryFirstRanker, RecipeRanker

__all__ = [
    "CustomRecipeResult",
    "ExpiryFirstRanker",
    "ExpiryStatus",
    "PREFERENCE_OPTIONS",
    "RecipeRanker",
    "classify_expiry",
    "cook_recipe",
    "expiry_phrase",
    "generate_custom_recipe",
    "is_urgent",
    "iter_eligible_batches",
    "plan_recipe_allocations",
    "synthesize_offline_recipe",
]

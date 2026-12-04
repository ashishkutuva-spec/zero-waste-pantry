"""Heap-backed generator allocation and transactional recipe cooking."""

from __future__ import annotations

import heapq
from datetime import date
from typing import Iterator, Sequence

from config import normalize_ingredient, normalize_unit
from engine.expiry import expiry_phrase, is_urgent
from pantry.decorators import log_inventory_action
from pantry.exceptions import InsufficientStockError, UnitMismatchError
from pantry.models import (
    BatchDeduction,
    IngredientShortage,
    PantryBatch,
    Recipe,
    RecipeEvaluation,
)
from pantry.storage import PantryRepository

_EPSILON = 1e-9


def iter_eligible_batches(
    batches: Sequence[PantryBatch],
    ingredient: str,
    reference_date: date,
) -> Iterator[PantryBatch]:
    """Yield non-expired batches for one ingredient in earliest-expiry, lowest-id order."""
    target_ingredient = normalize_ingredient(ingredient)
    heap: list[tuple[date, int, PantryBatch]] = []
    for batch in batches:
        if (
            batch.ingredient == target_ingredient
            and batch.expiry_date >= reference_date
            and batch.quantity > 0
        ):
            heapq.heappush(heap, (batch.expiry_date, batch.id, batch))

    while heap:
        _, _, next_batch = heapq.heappop(heap)
        yield next_batch


def _format_qty(value: float) -> str:
    if abs(value - round(value)) < _EPSILON:
        return str(int(round(value)))
    return f"{value:g}"


def _build_reason(
    recipe: Recipe,
    deductions: Sequence[BatchDeduction],
    shortages: Sequence[IngredientShortage],
    reference_date: date,
) -> str:
    if shortages:
        parts = [
            f"{_format_qty(s.missing)} {s.unit} {s.ingredient}"
            for s in shortages
        ]
        return "Missing " + ", ".join(parts)

    urgent_deductions = [
        d for d in deductions if is_urgent(d.expiry_date, reference_date)
    ]
    focus = min(
        urgent_deductions or deductions,
        key=lambda d: (d.expiry_date, d.batch_id),
        default=None,
    )
    if focus is None:
        return f"Ready to cook {recipe.name}"
    return f"Uses {focus.ingredient} {expiry_phrase(focus.expiry_date, reference_date)}"


def plan_recipe_allocations(
    recipe: Recipe,
    batches: Sequence[PantryBatch],
    reference_date: date,
) -> RecipeEvaluation:
    """Compute exact batch deductions or ingredient shortages without mutating storage."""
    deductions: list[BatchDeduction] = []
    shortages: list[IngredientShortage] = []
    urgent_ingredients: set[str] = set()
    earliest_urgent_expiry: date | None = None

    requirements: dict[str, tuple[str, float]] = {}
    for req in recipe.ingredients:
        ingredient = normalize_ingredient(req.ingredient)
        unit = normalize_unit(req.unit)
        existing_unit, total = requirements.get(ingredient, (unit, 0.0))
        if existing_unit != unit:
            raise UnitMismatchError(f"Recipe '{recipe.name}' uses multiple units for {ingredient}.")
        requirements[ingredient] = (unit, round(total + req.quantity, 6))

    for ingredient, (unit, quantity) in requirements.items():
        remaining_need = quantity
        available_total = 0.0

        for batch in iter_eligible_batches(batches, ingredient, reference_date):
            if batch.unit != unit:
                raise UnitMismatchError(
                    f"Recipe '{recipe.name}' requires {ingredient} in '{unit}', "
                    f"but batch #{batch.id} uses '{batch.unit}'."
                )

            available_total = round(available_total + batch.quantity, 6)
            if remaining_need <= _EPSILON:
                continue

            take_amount = round(min(batch.quantity, remaining_need), 6)
            deductions.append(
                BatchDeduction(
                    batch_id=batch.id,
                    ingredient=ingredient,
                    amount=take_amount,
                    unit=unit,
                    expiry_date=batch.expiry_date,
                )
            )
            if is_urgent(batch.expiry_date, reference_date):
                urgent_ingredients.add(ingredient)
                if earliest_urgent_expiry is None or batch.expiry_date < earliest_urgent_expiry:
                    earliest_urgent_expiry = batch.expiry_date

            remaining_need = round(remaining_need - take_amount, 6)
            if remaining_need <= _EPSILON:
                break

        if remaining_need > _EPSILON:
            shortages.append(
                IngredientShortage(
                    ingredient=ingredient,
                    needed=quantity,
                    available=available_total,
                    missing=remaining_need,
                    unit=unit,
                )
            )

    cookable = len(shortages) == 0
    reason = _build_reason(recipe, deductions, shortages, reference_date)

    return RecipeEvaluation(
        recipe=recipe,
        cookable=cookable,
        deductions=tuple(deductions) if cookable else (),
        shortages=tuple(shortages),
        urgent_ingredient_count=len(urgent_ingredients) if cookable else 0,
        earliest_urgent_expiry=earliest_urgent_expiry if cookable else None,
        reason=reason,
    )


@log_inventory_action("cook_recipe")
def cook_recipe(
    repo: PantryRepository,
    recipe: Recipe,
    reference_date: date,
    *,
    custom_recipe_token: str | None = None,
) -> RecipeEvaluation:
    """Recheck stock inside one SQLite transaction and deduct consumed batches atomically."""
    with repo.transaction() as conn:
        if custom_recipe_token is not None:
            repo.record_custom_cook(conn, custom_recipe_token)
        fresh_batches = repo.list_batches_with_conn(conn)
        evaluation = plan_recipe_allocations(recipe, fresh_batches, reference_date)
        if not evaluation.cookable:
            missing_summary = ", ".join(
                f"{_format_qty(s.missing)} {s.unit} {s.ingredient}"
                for s in evaluation.shortages
            )
            raise InsufficientStockError(
                f"Cannot cook {recipe.name}: missing {missing_summary}."
            )
        repo.apply_deductions(conn, evaluation.deductions)
        return evaluation

"""Tests for expiry boundaries, heapq generator allocation, ranking, and cooking."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from engine.allocator import cook_recipe, iter_eligible_batches, plan_recipe_allocations
from engine.expiry import ExpiryStatus, classify_expiry
from engine.ranking import ExpiryFirstRanker, RecipeRanker
from pantry.exceptions import InsufficientStockError
from pantry.models import PantryBatch, Recipe, RecipeIngredient
from pantry.storage import PantryRepository


def test_repeated_requirements_share_available_stock(repo, reference_date):
    repo.add_batch("eggs", 3, "pcs", reference_date)
    recipe = Recipe("eggs", "Eggs for two", "Cook the eggs.", (
        RecipeIngredient("eggs", 2, "pcs"), RecipeIngredient("eggs", 2, "pcs")
    ))
    evaluation = plan_recipe_allocations(recipe, repo.list_batches(), reference_date)
    assert not evaluation.cookable
    assert [shortage.missing for shortage in evaluation.shortages] == [1]
    with pytest.raises(InsufficientStockError):
        cook_recipe(repo, recipe, reference_date)
    assert repo.list_batches()[0].quantity == 3


@pytest.mark.parametrize(
    ("offset_days", "expected_status"),
    [
        (-1, ExpiryStatus.EXPIRED),      # T1: yesterday
        (0, ExpiryStatus.EXPIRES_TODAY), # T2: today
        (3, ExpiryStatus.EXPIRING_SOON), # T3: day 3 boundary
        (4, ExpiryStatus.FRESH),         # T4: day 4 fresh boundary
    ],
)
def test_expiry_date_boundaries(
    reference_date: date, offset_days: int, expected_status: ExpiryStatus
) -> None:
    target = reference_date + timedelta(days=offset_days)
    assert classify_expiry(target, reference_date) == expected_status


def test_heapq_generator_skips_expired_and_breaks_equal_dates_by_id(
    reference_date: date,
) -> None:
    same_date = reference_date + timedelta(days=2)
    batches = [
        PantryBatch(id=10, ingredient="spinach", quantity=50, unit="g", expiry_date=same_date, created_at="t"),
        PantryBatch(id=4, ingredient="spinach", quantity=50, unit="g", expiry_date=same_date, created_at="t"),
        PantryBatch(id=2, ingredient="spinach", quantity=99, unit="g", expiry_date=reference_date - timedelta(days=1), created_at="t"),
    ]
    ordered = list(iter_eligible_batches(batches, "spinach", reference_date))
    assert [b.id for b in ordered] == [4, 10]

    recipe = Recipe(
        id="test_spinach",
        name="Spinach Bowl",
        instructions="Steam spinach.",
        ingredients=(RecipeIngredient("spinach", 60, "g"),),
    )
    ev = plan_recipe_allocations(recipe, batches, reference_date)
    assert ev.cookable is True
    assert [(d.batch_id, d.amount) for d in ev.deductions] == [(4, 50), (10, 10)]


def test_exact_stock_consumes_cleanly(
    repo: PantryRepository, reference_date: date
) -> None:
    b1 = repo.add_batch("spinach", 40, "g", reference_date)
    b2 = repo.add_batch("spinach", 60, "g", reference_date + timedelta(days=4))
    recipe = Recipe(
        id="exact",
        name="Steamed Spinach",
        instructions="Steam.",
        ingredients=(RecipeIngredient("spinach", 100, "g"),),
    )

    ev = cook_recipe(repo, recipe, reference_date)
    assert ev.cookable is True
    assert [(d.batch_id, d.amount) for d in ev.deductions] == [(b1.id, 40), (b2.id, 60)]
    assert repo.list_batches() == []


def test_insufficient_stock_excludes_expired_and_reports_shortage(
    repo: PantryRepository, reference_date: date
) -> None:
    repo.add_batch("spinach", 60, "g", reference_date + timedelta(days=7))
    repo.add_batch("spinach", 50, "g", reference_date - timedelta(days=2))
    recipe = Recipe(
        id="spinach_only",
        name="Spinach Dish",
        instructions="Cook.",
        ingredients=(RecipeIngredient("spinach", 120, "g"),),
    )

    ev = plan_recipe_allocations(recipe, repo.list_batches(), reference_date)
    assert ev.cookable is False
    assert len(ev.shortages) == 1
    assert ev.shortages[0].available == 60
    assert ev.shortages[0].missing == 60

    with pytest.raises(InsufficientStockError):
        cook_recipe(repo, recipe, reference_date)


def test_ranking_tie_breakers_and_abc_contract(reference_date: date) -> None:
    ranker: RecipeRanker = ExpiryFirstRanker()
    assert isinstance(ranker, RecipeRanker)

    batches = [
        PantryBatch(1, "spinach", 100, "g", reference_date + timedelta(days=2), "t"),
        PantryBatch(2, "eggs", 2, "pcs", reference_date + timedelta(days=1), "t"),
        PantryBatch(3, "tomato", 2, "pcs", reference_date + timedelta(days=3), "t"),
    ]
    r_two_urgent = Recipe(
        "r1",
        "Zesty Omelette",
        "Cook.",
        (RecipeIngredient("spinach", 50, "g"), RecipeIngredient("eggs", 2, "pcs")),
    )
    r_one_earlier = Recipe(
        "r2",
        "Beta Eggs",
        "Cook.",
        (RecipeIngredient("eggs", 2, "pcs"),),
    )
    r_one_later = Recipe(
        "r3",
        "Alpha Tomato",
        "Cook.",
        (RecipeIngredient("tomato", 1, "pcs"),),
    )

    cookable, _ = ranker.evaluate_all([r_one_later, r_one_earlier, r_two_urgent], batches, reference_date)
    assert [ev.recipe.name for ev in cookable] == ["Zesty Omelette", "Beta Eggs", "Alpha Tomato"]


def test_acceptance_scenario_end_to_end(
    seeded_acceptance_repo: PantryRepository,
    sample_recipes: list[Recipe],
    reference_date: date,
) -> None:
    ranker = ExpiryFirstRanker()
    cookable, _ = ranker.evaluate_all(
        sample_recipes, seeded_acceptance_repo.list_batches(), reference_date
    )

    assert [ev.recipe.name for ev in cookable] == ["Spinach Omelette", "Plain Omelette"]
    assert cookable[0].reason == "Uses spinach expiring tomorrow"

    spinach_omelette = cookable[0].recipe
    cooked = cook_recipe(seeded_acceptance_repo, spinach_omelette, reference_date)
    assert cooked.cookable is True

    remaining = seeded_acceptance_repo.list_batches()
    assert len(remaining) == 2

    # Expired batch (50 g, D-2) comes first in list_batches order, untouched
    assert remaining[0].ingredient == "spinach"
    assert remaining[0].quantity == 50
    assert remaining[0].expiry_date == reference_date - timedelta(days=2)

    # Later usable spinach batch has 60 g left
    assert remaining[1].ingredient == "spinach"
    assert remaining[1].quantity == 60
    assert remaining[1].expiry_date == reference_date + timedelta(days=7)

    # Post-cook shortages on Spinach Omelette: missing 60 g spinach and 2 pcs eggs
    cookable_after, uncookable_after = ranker.evaluate_all(
        sample_recipes, remaining, reference_date
    )
    assert cookable_after == []
    spinach_eval = next(ev for ev in uncookable_after if ev.recipe.id == "spinach_omelette")
    assert [(s.ingredient, s.missing, s.unit) for s in spinach_eval.shortages] == [
        ("spinach", 60, "g"),
        ("eggs", 2, "pcs"),
    ]

"""Storage, validation, decorator logging, transaction rollback, and persistence tests."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pytest

from pantry.exceptions import (
    BatchNotFoundError,
    InsufficientStockError,
    InvalidDateError,
    InvalidIngredientError,
    InvalidQuantityError,
    UnitMismatchError,
)
from pantry.models import BatchDeduction
from pantry.storage import PantryRepository


def test_duplicate_ingredient_batches_preserve_separate_dates(
    repo: PantryRepository, reference_date: date
) -> None:
    b1 = repo.add_batch("Spinach", 80, "g", reference_date + timedelta(days=1))
    b2 = repo.add_batch("spinach", 100, "g", reference_date + timedelta(days=7))

    batches = repo.list_batches()
    assert len(batches) == 2
    assert b1.id != b2.id
    assert batches[0].quantity == 80
    assert batches[0].expiry_date == reference_date + timedelta(days=1)
    assert batches[1].quantity == 100
    assert batches[1].expiry_date == reference_date + timedelta(days=7)


@pytest.mark.parametrize("bad_qty", [0, -5, "0", "-1.5", "abc", True, float("nan")])
def test_invalid_quantities_raise_custom_exception(
    repo: PantryRepository, reference_date: date, bad_qty: object
) -> None:
    with pytest.raises(InvalidQuantityError):
        repo.add_batch("spinach", bad_qty, "g", reference_date)  # type: ignore[arg-type]
    assert repo.list_batches() == []


def test_invalid_ingredient_date_and_unit_raise_custom_exceptions(
    repo: PantryRepository, reference_date: date
) -> None:
    with pytest.raises(InvalidIngredientError):
        repo.add_batch("   ", 50, "g", reference_date)

    with pytest.raises(InvalidDateError):
        repo.add_batch("spinach", 50, "g", "04-12-2026")

    with pytest.raises(UnitMismatchError):
        repo.add_batch("spinach", 1, "l", reference_date)

    # Custom ingredient locks its first unit across subsequent batches
    repo.add_batch("tofu", 200, "g", reference_date)
    with pytest.raises(UnitMismatchError):
        repo.add_batch("tofu", 1, "pcs", reference_date + timedelta(days=2))


def test_crud_update_and_delete_batch(
    repo: PantryRepository, reference_date: date
) -> None:
    created = repo.add_batch("eggs", 2, "pcs", reference_date + timedelta(days=5))
    updated = repo.update_batch(created.id, 6, "pcs", reference_date + timedelta(days=6))
    assert updated.quantity == 6
    assert updated.expiry_date == reference_date + timedelta(days=6)

    repo.delete_batch(created.id)
    with pytest.raises(BatchNotFoundError):
        repo.get_batch(created.id)
    with pytest.raises(BatchNotFoundError):
        repo.delete_batch(created.id)


def test_aliases_and_compatible_units_are_normalized_on_add_and_edit(repo, reference_date):
    milk = repo.add_batch("Milk", 1, "litre", reference_date)
    assert (milk.quantity, milk.unit) == (1000, "ml")
    updated = repo.update_batch(milk.id, 0.75, "l", reference_date)
    assert (updated.quantity, updated.unit) == (750, "ml")
    assert repo.get_batch(milk.id) == updated

    potatoes = repo.add_batch("Potatoes", 0.2, "kg", reference_date)
    assert (potatoes.ingredient, potatoes.quantity, potatoes.unit) == ("potato", 200, "g")

    repo.add_batch("tofu", 200, "g", reference_date)
    tofu = repo.add_batch("tofu", 0.5, "kg", reference_date)
    assert (tofu.quantity, tofu.unit) == (500, "g")


def test_transaction_rolls_back_all_deductions_on_failure(
    repo: PantryRepository, reference_date: date
) -> None:
    spinach = repo.add_batch("spinach", 100, "g", reference_date + timedelta(days=1))
    eggs = repo.add_batch("eggs", 1, "pcs", reference_date + timedelta(days=2))

    # First deduction succeeds inside transaction, second fails -> must roll back first too.
    deductions = [
        BatchDeduction(spinach.id, "spinach", 80, "g", spinach.expiry_date),
        BatchDeduction(eggs.id, "eggs", 2, "pcs", eggs.expiry_date),
    ]
    with pytest.raises(InsufficientStockError):
        with repo.transaction() as conn:
            repo.apply_deductions(conn, deductions)

    assert repo.get_batch(spinach.id).quantity == 100
    assert repo.get_batch(eggs.id).quantity == 1


def test_inventory_persists_across_repository_restart(
    db_path: Path, reference_date: date
) -> None:
    repo_first = PantryRepository(db_path)
    b1 = repo_first.add_batch("spinach", 60, "g", reference_date + timedelta(days=7))

    # Simulate application restart by instantiating a brand new repository on same DB
    repo_restarted = PantryRepository(db_path)
    loaded = repo_restarted.list_batches()
    assert len(loaded) == 1
    assert loaded[0].id == b1.id
    assert loaded[0].quantity == 60
    assert loaded[0].expiry_date == reference_date + timedelta(days=7)


def test_audit_decorator_logs_success_and_failure(
    repo: PantryRepository, reference_date: date, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="pantry.audit"):
        repo.add_batch("spinach", 50, "g", reference_date)
        with pytest.raises(InvalidQuantityError):
            repo.add_batch("spinach", 0, "g", reference_date)

    messages = [record.getMessage() for record in caplog.records]
    assert any("action=add_batch status=SUCCESS" in msg for msg in messages)
    assert any("action=add_batch status=FAILED error=InvalidQuantityError" in msg for msg in messages)

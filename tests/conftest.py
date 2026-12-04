"""Shared pytest fixtures with deterministic reference date and isolated SQLite DB."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RECIPES_PATH
from pantry.models import Recipe
from pantry.storage import PantryRepository, load_recipes


@pytest.fixture
def reference_date() -> date:
    """Fixed reference date so every test run produces identical results."""
    return date(2026, 12, 4)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Temporary SQLite database path per test."""
    return tmp_path / "test_pantry.db"


@pytest.fixture
def repo(db_path: Path) -> PantryRepository:
    """Fresh PantryRepository backed by a temporary SQLite database."""
    return PantryRepository(db_path)


@pytest.fixture
def sample_recipes() -> list[Recipe]:
    """Load curated recipes from the local JSON collection."""
    return load_recipes(RECIPES_PATH)


@pytest.fixture
def seeded_acceptance_repo(repo: PantryRepository, reference_date: date) -> PantryRepository:
    """Populate the acceptance scenario batches using fixed offsets from reference_date."""
    repo.add_batch("spinach", 80, "g", reference_date + timedelta(days=1))
    repo.add_batch("spinach", 100, "g", reference_date + timedelta(days=7))
    repo.add_batch("eggs", 2, "pcs", reference_date + timedelta(days=5))
    repo.add_batch("spinach", 50, "g", reference_date - timedelta(days=2))
    return repo

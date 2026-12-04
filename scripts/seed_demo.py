"""Repeatable demo database seeder using dates relative to today."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEMO_DB_PATH
from pantry.storage import PantryRepository


def seed_demo_database(
    db_path: Path = DEMO_DB_PATH,
    reference_date: date | None = None,
    reset: bool = False,
) -> list[int]:
    """Populate a separate demo database with the acceptance scenario batches."""
    today = reference_date or date.today()
    if reset and db_path.exists():
        db_path.unlink()

    repo = PantryRepository(db_path)
    if repo.list_batches():
        print(f"Database {db_path} already has data. Pass --reset to recreate it.")
        return []

    batches = [
        ("spinach", 80, "g", today + timedelta(days=1)),
        ("spinach", 100, "g", today + timedelta(days=7)),
        ("eggs", 2, "pcs", today + timedelta(days=5)),
        ("spinach", 50, "g", today - timedelta(days=2)),
    ]
    created_ids: list[int] = []
    for ingredient, qty, unit, expiry in batches:
        batch = repo.add_batch(ingredient, qty, unit, expiry)
        created_ids.append(batch.id)
    return created_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Zero Waste Pantry Engine demo database.")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEMO_DB_PATH,
        help="Target SQLite database path (defaults to demo_pantry.db).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing target database before seeding.",
    )
    args = parser.parse_args()

    ids = seed_demo_database(db_path=args.db, reset=args.reset)
    if ids:
        print(f"Seeded {len(ids)} demo batches into {args.db} (IDs: {ids}).")


if __name__ == "__main__":
    main()

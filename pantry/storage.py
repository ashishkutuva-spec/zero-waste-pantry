"""SQLite persistence, validation, and transaction management for pantry batches."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from config import (
    CANONICAL_UNITS,
    PREFERRED_UNITS,
    RECIPES_PATH,
    normalize_ingredient,
    normalize_unit,
    unit_conversion,
)
from pantry.decorators import log_inventory_action
from pantry.exceptions import (
    BatchNotFoundError,
    InsufficientStockError,
    InventoryBusyError,
    InvalidDateError,
    InvalidIngredientError,
    InvalidQuantityError,
    RecipeAlreadyCookedError,
    UnitMismatchError,
)
from pantry.models import BatchDeduction, PantryBatch, Recipe, RecipeIngredient

_EPSILON = 1e-9
MIN_QUANTITY = 0.000001

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS batches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ingredient  TEXT    NOT NULL,
    quantity    REAL    NOT NULL CHECK (quantity > 0),
    unit        TEXT    NOT NULL,
    expiry_date TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_batches_ing_exp
    ON batches (ingredient, expiry_date, id);

CREATE TABLE IF NOT EXISTS cooked_custom_recipes (
    recipe_token TEXT PRIMARY KEY,
    cooked_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS removed_batches (
    undo_token TEXT PRIMARY KEY,
    id INTEGER NOT NULL,
    ingredient TEXT NOT NULL,
    quantity REAL NOT NULL,
    unit TEXT NOT NULL,
    expiry_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    removed_at INTEGER NOT NULL
);
"""


def parse_quantity(value: float | int | str, *, multiplier: float = 1.0) -> float:
    """Validate and parse a strictly positive numeric quantity."""
    if isinstance(value, bool):
        raise InvalidQuantityError("Quantity must be a positive number.")
    try:
        qty = float(value) * multiplier
    except (TypeError, ValueError) as exc:
        raise InvalidQuantityError(f"Invalid quantity: {value!r}") from exc
    if not math.isfinite(qty) or qty <= 0:
        raise InvalidQuantityError("Quantity must be greater than zero.")
    if qty < MIN_QUANTITY:
        raise InvalidQuantityError(f"Quantity must be at least {MIN_QUANTITY:.6f}.")
    return round(qty, 6)


def parse_expiry_date(value: date | str) -> date:
    """Parse an ISO-8601 date string (YYYY-MM-DD) or date object."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise InvalidDateError("Expiry date is required in YYYY-MM-DD format.")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise InvalidDateError(f"Invalid expiry date {value!r}; expected YYYY-MM-DD.") from exc


def _row_to_batch(row: sqlite3.Row) -> PantryBatch:
    return PantryBatch(
        id=int(row["id"]),
        ingredient=str(row["ingredient"]),
        quantity=float(row["quantity"]),
        unit=str(row["unit"]),
        expiry_date=date.fromisoformat(str(row["expiry_date"])),
        created_at=str(row["created_at"]),
    )


class PantryRepository:
    """SQLite-backed repository for ingredient batches and atomic deductions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Manage an explicit SQLite transaction with automatic rollback on failure."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except sqlite3.OperationalError as exc:
            if conn.in_transaction:
                conn.rollback()
            if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise InventoryBusyError("The pantry is busy. Please try again.") from exc
            raise
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _prepare_batch_values(
        conn: sqlite3.Connection,
        ingredient: str,
        quantity: float | int | str,
        unit: str,
        *,
        existing_batch: PantryBatch | None = None,
    ) -> tuple[str, float, str]:
        norm_ing = normalize_ingredient(ingredient)
        if not norm_ing:
            raise InvalidIngredientError("Ingredient name cannot be empty.")

        norm_unit = normalize_unit(unit)
        if not norm_unit:
            raise UnitMismatchError(f"Unit is required for '{norm_ing}'.")

        row = conn.execute(
            "SELECT unit FROM batches WHERE ingredient = ? AND id != ? ORDER BY id LIMIT 1",
            (norm_ing, existing_batch.id if existing_batch else 0),
        ).fetchone()
        preferred = PREFERRED_UNITS.get(norm_ing, norm_unit)
        if unit_conversion(norm_unit, preferred) is None:
            preferred = norm_unit
        expected_unit = CANONICAL_UNITS.get(norm_ing)
        if expected_unit is None:
            expected_unit = normalize_unit(row["unit"]) if row else preferred
        multiplier = unit_conversion(norm_unit, expected_unit)
        if multiplier is None:
            # Older aliases could have a different unit before they became equivalent.
            if (existing_batch and existing_batch.ingredient != norm_ing
                    and norm_unit == normalize_unit(existing_batch.unit)):
                return existing_batch.ingredient, parse_quantity(quantity), existing_batch.unit
            raise UnitMismatchError(
                f"'{norm_ing}' uses '{expected_unit}'. Enter a compatible unit."
            )
        return norm_ing, parse_quantity(quantity, multiplier=multiplier), expected_unit

    def list_batches_with_conn(self, conn: sqlite3.Connection) -> list[PantryBatch]:
        """Read all pantry batches ordered by earliest expiry date and batch id."""
        rows = conn.execute(
            """
            SELECT id, ingredient, quantity, unit, expiry_date, created_at
            FROM batches
            ORDER BY expiry_date ASC, id ASC
            """
        ).fetchall()
        return [_row_to_batch(row) for row in rows]

    def list_batches(self) -> list[PantryBatch]:
        """Return all stored batches ordered by earliest expiry date."""
        conn = self._connect()
        try:
            return self.list_batches_with_conn(conn)
        finally:
            conn.close()

    def get_batch(self, batch_id: int) -> PantryBatch:
        """Return one batch by ID or raise BatchNotFoundError."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT id, ingredient, quantity, unit, expiry_date, created_at
                FROM batches
                WHERE id = ?
                """,
                (batch_id,),
            ).fetchone()
            if row is None:
                raise BatchNotFoundError(f"Batch #{batch_id} was not found.")
            return _row_to_batch(row)
        finally:
            conn.close()

    @log_inventory_action("add_batch")
    def add_batch(
        self,
        ingredient: str,
        quantity: float | int | str,
        unit: str,
        expiry_date: date | str,
    ) -> PantryBatch:
        """Validate and insert a new batch while preserving separate expiry rows."""
        parsed_date = parse_expiry_date(expiry_date)
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self.transaction() as conn:
            norm_ing, parsed_qty, norm_unit = self._prepare_batch_values(
                conn, ingredient, quantity, unit
            )
            cursor = conn.execute(
                """
                INSERT INTO batches (ingredient, quantity, unit, expiry_date, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (norm_ing, parsed_qty, norm_unit, parsed_date.isoformat(), created_at),
            )
            batch_id = int(cursor.lastrowid)

        return PantryBatch(
            id=batch_id,
            ingredient=norm_ing,
            quantity=parsed_qty,
            unit=norm_unit,
            expiry_date=parsed_date,
            created_at=created_at,
        )

    @log_inventory_action("update_batch")
    def update_batch(
        self,
        batch_id: int,
        quantity: float | int | str,
        unit: str,
        expiry_date: date | str,
    ) -> PantryBatch:
        """Update an existing batch's quantity, unit, and expiry date."""
        parsed_date = parse_expiry_date(expiry_date)

        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM batches WHERE id = ?",
                (batch_id,),
            ).fetchone()
            if existing is None:
                raise BatchNotFoundError(f"Batch #{batch_id} was not found.")

            batch = _row_to_batch(existing)
            norm_ing, parsed_qty, norm_unit = self._prepare_batch_values(
                conn,
                batch.ingredient,
                quantity,
                unit,
                existing_batch=batch,
            )
            conn.execute(
                """
                UPDATE batches
                SET ingredient = ?, quantity = ?, unit = ?, expiry_date = ?
                WHERE id = ?
                """,
                (norm_ing, parsed_qty, norm_unit, parsed_date.isoformat(), batch_id),
            )
            created_at = str(existing["created_at"])

        return PantryBatch(
            id=batch_id,
            ingredient=norm_ing,
            quantity=parsed_qty,
            unit=norm_unit,
            expiry_date=parsed_date,
            created_at=created_at,
        )

    @log_inventory_action("delete_batch")
    def delete_batch(self, batch_id: int, *, undo_token: str | None = None) -> None:
        """Delete a single batch by ID or raise BatchNotFoundError."""
        with self.transaction() as conn:
            if undo_token is not None:
                now = int(datetime.now(timezone.utc).timestamp())
                conn.execute("DELETE FROM removed_batches WHERE removed_at <= ?", (now - 600,))
                conn.execute(
                    """
                    INSERT INTO removed_batches
                    SELECT ?, id, ingredient, quantity, unit, expiry_date, created_at, ?
                    FROM batches WHERE id = ?
                    """,
                    (undo_token, now, batch_id),
                )
            cursor = conn.execute("DELETE FROM batches WHERE id = ?", (batch_id,))
            if cursor.rowcount == 0:
                raise BatchNotFoundError(f"Batch #{batch_id} was not found.")

    @log_inventory_action("restore_batch")
    def restore_batch(self, undo_token: str) -> PantryBatch:
        """Restore the original batch once during its undo window."""
        now = int(datetime.now(timezone.utc).timestamp())
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM removed_batches WHERE undo_token = ? AND removed_at > ?",
                (undo_token, now - 600),
            ).fetchone()
            if row is None:
                raise BatchNotFoundError("This removal can no longer be undone.")
            batch = _row_to_batch(row)
            ingredient, quantity, unit = self._prepare_batch_values(
                conn, batch.ingredient, batch.quantity, batch.unit, existing_batch=batch
            )
            conn.execute(
                """
                INSERT INTO batches (id, ingredient, quantity, unit, expiry_date, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (batch.id, ingredient, quantity, unit,
                 batch.expiry_date.isoformat(), batch.created_at),
            )
            conn.execute("DELETE FROM removed_batches WHERE undo_token = ?", (undo_token,))
        return replace(batch, ingredient=ingredient, quantity=quantity, unit=unit)

    def apply_deductions(
        self,
        conn: sqlite3.Connection,
        deductions: Sequence[BatchDeduction],
    ) -> None:
        """Apply planned batch deductions inside an active SQLite transaction."""
        for item in deductions:
            row = conn.execute(
                "SELECT quantity FROM batches WHERE id = ?",
                (item.batch_id,),
            ).fetchone()
            if row is None:
                raise InsufficientStockError(
                    f"Batch #{item.batch_id} ({item.ingredient}) is no longer available."
                )

            current_qty = float(row["quantity"])
            if current_qty + _EPSILON < item.amount:
                raise InsufficientStockError(
                    f"Insufficient quantity in batch #{item.batch_id} for {item.ingredient}."
                )

            remaining = round(current_qty - item.amount, 6)
            if remaining <= _EPSILON:
                conn.execute("DELETE FROM batches WHERE id = ?", (item.batch_id,))
            else:
                conn.execute(
                    "UPDATE batches SET quantity = ? WHERE id = ?",
                    (remaining, item.batch_id),
                )

    def record_recipe_cook(self, conn: sqlite3.Connection, token: str) -> None:
        """Claim a one-time recipe ID in the same transaction as its deductions."""
        now = int(datetime.now(timezone.utc).timestamp())
        # Earlier databases already use this table for generated recipe confirmations.
        conn.execute("DELETE FROM cooked_custom_recipes WHERE cooked_at < ?", (now - 86400,))
        cursor = conn.execute(
            "INSERT OR IGNORE INTO cooked_custom_recipes (recipe_token, cooked_at) VALUES (?, ?)",
            (token, now),
        )
        if cursor.rowcount == 0:
            raise RecipeAlreadyCookedError("This recipe has already been logged.")


def load_recipes(recipes_path: Path | str = RECIPES_PATH) -> list[Recipe]:
    """Load curated recipes from the local JSON file."""
    path = Path(recipes_path)
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    recipes: list[Recipe] = []
    for item in raw_items:
        steps = tuple(item.get("steps", ()))
        ingredients = tuple(
            RecipeIngredient(
                ingredient=normalize_ingredient(str(ing["ingredient"])),
                quantity=parse_quantity(ing["quantity"]),
                unit=normalize_unit(str(ing["unit"])),
            )
            for ing in item["ingredients"]
        )
        recipes.append(
            Recipe(
                id=str(item["id"]),
                name=str(item["name"]),
                instructions=item.get("instructions", " ".join(steps)),
                ingredients=ingredients,
                steps=steps,
                servings=item.get("servings"),
                cook_minutes=item.get("cook_minutes"),
            )
        )
    return recipes

"""Flask web application and HTTP route handlers for Zero Waste Pantry Engine."""

from __future__ import annotations

import os
import secrets
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from flask import Flask, flash, redirect, render_template, request, url_for
from itsdangerous import BadData, URLSafeTimedSerializer

from config import (
    CANONICAL_UNITS,
    DEFAULT_DB_PATH,
    EXPIRY_SOON_DAYS,
    INGREDIENT_ALIASES,
    PREFERRED_UNITS,
    RECIPES_PATH,
    normalize_ingredient,
    normalize_unit,
)
from engine.allocator import cook_recipe
from engine.custom_chef import (
    PREFERENCE_OPTIONS,
    CustomRecipeResult,
    generate_custom_recipe,
    is_supported_chef_input,
    synthesize_offline_recipe,
)
from engine.expiry import ExpiryStatus, classify_expiry, expiry_phrase, is_urgent
from engine.ranking import ExpiryFirstRanker
from pantry.exceptions import (
    BatchNotFoundError,
    InsufficientStockError,
    InventoryBusyError,
    InvalidDateError,
    InvalidIngredientError,
    InvalidQuantityError,
    PantryError,
    RecipeAlreadyCookedError,
    UnitMismatchError,
)
from pantry.models import PantryBatch, Recipe, RecipeIngredient
from pantry.storage import MIN_QUANTITY, PantryRepository, load_recipes


COOK_CONFIRMATION_MAX_AGE = 6 * 60 * 60


def _format_quantity(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0")


def _form_errors(error: PantryError) -> dict[str, str]:
    fields = {
        InvalidIngredientError: "ingredient",
        InvalidQuantityError: "quantity",
        UnitMismatchError: "unit",
        InvalidDateError: "expiry_date",
    }
    return {fields.get(type(error), "form"): str(error)}


def _partition_batches(
    batches: list[PantryBatch],
    today: date,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, int]]:
    active_rows: list[dict[str, object]] = []
    expired_rows: list[dict[str, object]] = []
    counts = {
        "total_active": 0,
        "expires_today": 0,
        "expiring_soon": 0,
        "fresh": 0,
        "expired": 0,
    }

    for batch in batches:
        status = classify_expiry(batch.expiry_date, today)
        entry = {
            "batch": batch,
            "status": status,
            "phrase": expiry_phrase(batch.expiry_date, today),
        }
        if status == ExpiryStatus.EXPIRED:
            expired_rows.append(entry)
            counts["expired"] += 1
        else:
            active_rows.append(entry)
            counts["total_active"] += 1
            counts[status.value] += 1

    return active_rows, expired_rows, counts


def create_app(
    db_path: Path | str | None = None,
    recipes_path: Path | str | None = None,
    reference_date_provider: Callable[[], date] | None = None,
    custom_recipe_provider: Callable[[list[PantryBatch], date, str], CustomRecipeResult | None]
    | None = None,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    recipe_signer = URLSafeTimedSerializer(app.secret_key, salt="custom-pantry-recipe")
    app.jinja_env.globals["min_quantity"] = f"{MIN_QUANTITY:.6f}"

    resolved_db = Path(
        db_path
        if db_path is not None
        else os.environ.get("PANTRY_DB_PATH", str(DEFAULT_DB_PATH))
    )
    resolved_recipes = Path(recipes_path) if recipes_path is not None else RECIPES_PATH
    today_fn = reference_date_provider or date.today

    repo = PantryRepository(resolved_db)
    recipes = load_recipes(resolved_recipes)
    recipe_map: dict[str, Recipe] = {recipe.id: recipe for recipe in recipes}
    ranker = ExpiryFirstRanker()

    app.jinja_env.filters["fmt_qty"] = _format_quantity

    def _pantry_context(form_data: dict[str, str] | None = None) -> dict[str, object]:
        today = today_fn()
        active_rows, expired_rows, counts = _partition_batches(repo.list_batches(), today)
        unit_suggestions = dict(PREFERRED_UNITS)
        unit_suggestions.update(
            (normalize_ingredient(row["batch"].ingredient), normalize_unit(row["batch"].unit))
            for row in [*expired_rows, *active_rows]
        )
        unit_suggestions.update(CANONICAL_UNITS)
        unit_suggestions.update(
            (alias, unit_suggestions[ingredient])
            for alias, ingredient in INGREDIENT_ALIASES.items()
        )
        return {
            "active_rows": active_rows,
            "expired_rows": expired_rows,
            "counts": counts,
            "today": today,
            "urgent_until": today + timedelta(days=EXPIRY_SOON_DAYS),
            "unit_suggestions": unit_suggestions,
            "expiry_shortcuts": (
                ("Today", today),
                ("Tomorrow", today + timedelta(days=1)),
                ("In 3 days", today + timedelta(days=3)),
            ),
            "form_data": form_data or {},
        }

    def _serialize_recipe(recipe: Recipe) -> dict[str, object]:
        return {
            "id": recipe.id,
            "name": recipe.name,
            "instructions": recipe.instructions,
            "ingredients": [
                {"ingredient": i.ingredient, "quantity": i.quantity, "unit": i.unit}
                for i in recipe.ingredients
            ],
        }

    def _deserialize_recipe(payload: dict[str, object]) -> Recipe:
        raw_ings = payload.get("ingredients", [])
        ingredients = tuple(
            RecipeIngredient(
                ingredient=str(item["ingredient"]),
                quantity=float(item["quantity"]),
                unit=str(item["unit"]),
            )
            for item in raw_ings  # type: ignore[attr-defined]
        )
        return Recipe(
            id=str(payload["id"]),
            name=str(payload["name"]),
            instructions=str(payload["instructions"]),
            ingredients=ingredients,
        )

    def _recipes_context(
        preference: str = "any",
        variant: int = 0,
        *,
        online: bool = False,
    ) -> dict[str, object]:
        today = today_fn()
        selected_pref = preference if preference in PREFERENCE_OPTIONS else "any"
        batches = repo.list_batches()
        cookable, uncookable = ranker.evaluate_all(recipes, batches, today)
        if custom_recipe_provider is not None:
            custom_result = custom_recipe_provider(batches, today, selected_pref)
        else:
            custom_result = generate_custom_recipe(
                batches, today, selected_pref, api_key=None if online else "", variant=variant
            )
        recipe_token = None
        if custom_result is not None and custom_result.evaluation.cookable:
            recipe_token = recipe_signer.dumps({
                "recipe": _serialize_recipe(custom_result.evaluation.recipe),
                "id": secrets.token_urlsafe(16),
            })
        return {
            "cookable": cookable,
            "uncookable": uncookable,
            "custom_result": custom_result,
            "custom_recipe_token": recipe_token,
            "saved_recipe_tokens": {
                item.recipe.id: recipe_signer.dumps({
                    "recipe_id": item.recipe.id,
                    "id": secrets.token_urlsafe(16),
                })
                for item in cookable
            },
            "online_available": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "skipped_chef_items": sorted({
                batch.ingredient for batch in batches
                if batch.expiry_date >= today and not is_supported_chef_input(batch.ingredient, batch.unit)
            }),
            "selected_style": selected_pref,
            "next_variant": (variant + 1) % 10000,
            "preference_options": PREFERENCE_OPTIONS,
            "today": today,
        }

    @app.route("/")
    @app.route("/dashboard")
    def dashboard() -> str:
        context = _pantry_context()
        today = context["today"]
        active_rows = context["active_rows"]
        batches = [row["batch"] for row in active_rows]
        urgent_stock = {
            (normalize_ingredient(batch.ingredient), normalize_unit(batch.unit)) for batch in batches
            if is_urgent(batch.expiry_date, today)
        }
        if urgent_stock:
            cookable, uncookable = ranker.evaluate_all(recipes, batches, today)
            recommended = next((item for item in cookable if item.urgent_ingredient_count), None)
            anchor = f"recipe-{recommended.recipe.id}" if recommended else "pantry-chef"
            if recommended is None:
                offline = synthesize_offline_recipe(batches, today)
                if offline is not None and offline.evaluation.urgent_ingredient_count:
                    recommended = offline.evaluation
            if recommended is not None:
                urgent_use = min(
                    (d for d in recommended.deductions if is_urgent(d.expiry_date, today)),
                    key=lambda d: (d.expiry_date, d.batch_id),
                )
                context.update(
                    recommended_recipe=recommended.recipe,
                    recommended_url=url_for("recipes_view", _anchor=anchor),
                    urgent_use=urgent_use,
                    urgent_phrase=expiry_phrase(urgent_use.expiry_date, today),
                )
            else:
                closest = next(
                    (item for item in uncookable if any(
                        (req.ingredient, req.unit) in urgent_stock for req in item.recipe.ingredients
                    )),
                    None,
                )
                if closest is not None:
                    context.update(
                        closest_recipe=closest,
                        recommended_url=url_for(
                            "recipes_view", show_missing=1, _anchor=f"recipe-{closest.recipe.id}"
                        ),
                    )
        return render_template("dashboard.html", **context)

    @app.route("/pantry")
    def pantry() -> str:
        return render_template("pantry.html", **_pantry_context())

    @app.route("/batches/add", methods=["POST"])
    def add_batch() -> tuple[str, int] | object:
        form_data = {
            "ingredient": request.form.get("ingredient", ""),
            "quantity": request.form.get("quantity", ""),
            "unit": request.form.get("unit", ""),
            "expiry_date": request.form.get("expiry_date", ""),
        }
        try:
            created = repo.add_batch(
                ingredient=form_data["ingredient"],
                quantity=form_data["quantity"],
                unit=form_data["unit"],
                expiry_date=form_data["expiry_date"],
            )
        except PantryError as exc:
            return render_template(
                "pantry.html", **_pantry_context(form_data), errors=_form_errors(exc)
            ), 503 if isinstance(exc, InventoryBusyError) else 400

        note = ""
        if not is_supported_chef_input(created.ingredient, created.unit):
            note = " Pantry Chef skips this name or unit."
        flash(
            f"Added {_format_quantity(created.quantity)} {created.unit} "
            f"{created.ingredient} (expires {created.expiry_date.isoformat()}).{note}",
            "success",
        )
        return redirect(url_for("pantry"))

    @app.route("/batches/<int:batch_id>/edit", methods=["GET", "POST"])
    def edit_batch(batch_id: int) -> tuple[str, int] | object:
        try:
            batch = repo.get_batch(batch_id)
        except BatchNotFoundError as exc:
            flash(str(exc), "error")
            return render_template("pantry.html", **_pantry_context()), 404

        if request.method == "GET":
            return render_template("edit_batch.html", batch=batch, today=today_fn())

        quantity_raw = request.form.get("quantity", "")
        unit_raw = request.form.get("unit", "")
        expiry_raw = request.form.get("expiry_date", "")
        try:
            updated = repo.update_batch(
                batch_id=batch_id,
                quantity=quantity_raw,
                unit=unit_raw,
                expiry_date=expiry_raw,
            )
        except PantryError as exc:
            return (
                render_template(
                    "edit_batch.html",
                    batch=batch,
                    today=today_fn(),
                    form_quantity=quantity_raw,
                    form_unit=unit_raw,
                    form_expiry=expiry_raw,
                    errors=_form_errors(exc),
                ),
                503 if isinstance(exc, InventoryBusyError) else 400,
            )

        flash(
            f"Updated batch #{updated.id} ({updated.ingredient}) to "
            f"{_format_quantity(updated.quantity)} {updated.unit} "
            f"expiring {updated.expiry_date.isoformat()}.",
            "success",
        )
        return redirect(url_for("pantry"))

    @app.route("/batches/<int:batch_id>/delete", methods=["POST"])
    def delete_batch(batch_id: int) -> tuple[str, int] | object:
        undo_token = secrets.token_urlsafe(24)
        try:
            repo.delete_batch(batch_id, undo_token=undo_token)
        except BatchNotFoundError as exc:
            flash(str(exc), "error")
            return render_template("pantry.html", **_pantry_context()), 404
        except InventoryBusyError as exc:
            flash(str(exc), "error")
            return render_template("pantry.html", **_pantry_context()), 503

        flash(f"Removed batch #{batch_id}.", "success")
        flash(undo_token, "undo")
        next_target = request.form.get("next", "")
        if next_target in ("dashboard", "pantry"):
            return redirect(url_for(next_target))
        return redirect(url_for("pantry"))

    @app.route("/batches/restore", methods=["POST"])
    def restore_batch() -> object:
        next_target = request.form.get("next")
        target = next_target if next_target in {"dashboard", "pantry"} else "pantry"
        undo_token = request.form.get("undo_token", "")
        try:
            batch = repo.restore_batch(undo_token)
        except PantryError as exc:
            flash(str(exc), "error")
            if isinstance(exc, (InventoryBusyError, UnitMismatchError)):
                flash(undo_token, "undo")
        else:
            flash(f"Restored {batch.ingredient} (batch #{batch.id}).", "success")
        return redirect(url_for(target))

    def _read_variant(value: str) -> int:
        try:
            return max(0, min(9999, int(value)))
        except ValueError:
            return 0

    @app.route("/recipes")
    def recipes_view() -> str:
        style = request.args.get("style", "any")
        variant = _read_variant(request.args.get("variant", "0"))
        return render_template("recipes.html", **_recipes_context(style, variant=variant))

    @app.route("/recipes/generate", methods=["POST"])
    def generate_recipe_route() -> str:
        style = request.form.get("style", "any")
        variant = _read_variant(request.form.get("variant", "0"))
        context = _recipes_context(style, variant, online=request.form.get("source") == "gemini")
        return render_template("recipes.html", **context)

    @app.route("/recipes/custom/cook", methods=["POST"])
    def cook_custom_recipe_route() -> tuple[str, int] | object:
        style = request.form.get("style", "any")
        try:
            payload = recipe_signer.loads(
                request.form.get("recipe_token", ""), max_age=COOK_CONFIRMATION_MAX_AGE
            )
            if "recipe" not in payload:
                raise BadData("The confirmation is for a saved recipe.")
        except BadData:
            flash("That recipe has expired or is unavailable. Please generate it again.", "error")
            return render_template("recipes.html", **_recipes_context(style)), 409
        recipe = _deserialize_recipe(payload["recipe"])
        if any(not is_supported_chef_input(item.ingredient, item.unit) for item in recipe.ingredients):
            flash("This recipe includes an unsupported ingredient or unit. Generate it again.", "error")
            return render_template("recipes.html", **_recipes_context(style)), 409
        today = today_fn()
        try:
            evaluation = cook_recipe(repo, recipe, today, confirmation_id=payload["id"])
        except (InsufficientStockError, RecipeAlreadyCookedError) as exc:
            flash(str(exc), "error")
            return render_template("recipes.html", **_recipes_context(style)), 409
        except PantryError as exc:
            flash(str(exc), "error")
            return render_template("recipes.html", **_recipes_context(style)), (
                503 if isinstance(exc, InventoryBusyError) else 400
            )

        used_summary = ", ".join(
            f"{_format_quantity(d.amount)} {d.unit} {d.ingredient} (batch #{d.batch_id})"
            for d in evaluation.deductions
        )
        flash(f"Cooked custom recipe {recipe.name}! Deducted: {used_summary}.", "success")
        return redirect(url_for("recipes_view", style=style))

    @app.route("/recipes/<recipe_id>/cook", methods=["POST"])
    def cook_recipe_route(recipe_id: str) -> tuple[str, int] | object:
        style = request.form.get("style", "any")
        recipe = recipe_map.get(recipe_id)
        if recipe is None:
            flash(f"Recipe '{recipe_id}' was not found.", "error")
            return render_template("recipes.html", **_recipes_context(style)), 404

        try:
            payload = recipe_signer.loads(
                request.form.get("cook_token", ""), max_age=COOK_CONFIRMATION_MAX_AGE
            )
            if payload.get("recipe_id") != recipe_id:
                raise BadData("The confirmation is for a different recipe.")
        except BadData:
            flash("Open this recipe and confirm again to log it.", "error")
            return render_template("recipes.html", **_recipes_context(style)), 409

        try:
            evaluation = cook_recipe(repo, recipe, today_fn(), confirmation_id=payload["id"])
        except (InsufficientStockError, RecipeAlreadyCookedError) as exc:
            flash(str(exc), "error")
            return render_template("recipes.html", **_recipes_context(style)), 409
        except PantryError as exc:
            flash(str(exc), "error")
            return render_template("recipes.html", **_recipes_context(style)), (
                503 if isinstance(exc, InventoryBusyError) else 400
            )

        used_summary = ", ".join(
            f"{_format_quantity(d.amount)} {d.unit} {d.ingredient} (batch #{d.batch_id})"
            for d in evaluation.deductions
        )
        flash(f"Cooked {recipe.name}! Deducted: {used_summary}.", "success")
        return redirect(url_for("recipes_view", style=style))

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)

"""Dynamic custom recipe generator with optional Gemini API and offline fallback."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Sequence

from config import CANONICAL_UNITS, PREFERRED_UNITS, normalize_ingredient, normalize_unit, unit_conversion
from engine.allocator import plan_recipe_allocations
from engine.expiry import is_urgent
from engine.gemini_client import (
    GeminiAllModelsFailedError,
    call_gemini_with_model_fallback,
)
from pantry.exceptions import UnitMismatchError
from pantry.models import PantryBatch, Recipe, RecipeEvaluation, RecipeIngredient

logger = logging.getLogger("pantry.custom_chef")

PREFERENCE_OPTIONS: dict[str, str] = {
    "any": "Any (Balanced Meal)",
    "vegetarian": "Vegetarian",
    "skillet": "Quick Skillet / Stir-Fry",
    "bowl": "Comfort Bowl / Hash",
}

_IGNORABLE_PANTRY_STAPLES = {"salt", "pepper", "black pepper", "oil", "olive oil", "water"}

_CATEGORY_MAP: dict[str, str] = {
    "potato": "root_veg",
    "sweet potato": "root_veg",
    "carrot": "root_veg",
    "beetroot": "root_veg",
    "spinach": "leafy",
    "kale": "leafy",
    "cabbage": "leafy",
    "lettuce": "leafy",
    "eggs": "protein",
    "paneer": "protein",
    "tofu": "protein",
    "beans": "protein",
    "chickpeas": "protein",
    "moong dal": "protein",
    "rice": "grain",
    "poha": "grain",
    "pasta": "grain",
    "bread": "bread",
    "oats": "grain",
    "tomato": "aromatic",
    "onion": "aromatic",
    "garlic": "aromatic",
    "ginger": "aromatic",
    "capsicum": "veggie",
    "mushroom": "veggie",
    "broccoli": "veggie",
    "peas": "veggie",
    "zucchini": "veggie",
    "cheese": "dairy",
    "vegetarian cheese": "dairy",
    "butter": "dairy",
    "milk": "dairy",
    "yogurt": "dairy",
    "chocolate": "sweet",
}

_VEGETARIAN_INGREDIENTS = {
    "potato", "sweet potato", "carrot", "beetroot", "spinach", "kale", "cabbage",
    "lettuce", "paneer", "tofu", "beans", "chickpeas", "rice", "pasta", "bread",
    "oats", "tomato", "onion", "garlic", "ginger", "capsicum", "mushroom",
    "broccoli", "vegetarian cheese", "butter", "milk", "yogurt", "poha", "moong dal", "peas",
    "chocolate", "zucchini",
}
_POULTRY_INGREDIENTS = {
    "chicken", "chicken breast", "chicken breasts", "chicken thigh", "chicken thighs",
    "chicken drumsticks", "chicken wings", "ground chicken", "turkey", "turkey breast",
    "ground turkey", "duck", "duck breast", "poultry",
}


def _is_poultry(ingredient: str) -> bool:
    return ingredient.replace("-", " ") in _POULTRY_INGREDIENTS


def is_supported_food(ingredient: str) -> bool:
    """Check whether Pantry Chef recognizes this pantry name as food."""
    name = normalize_ingredient(ingredient)
    return name in _CATEGORY_MAP or _is_poultry(name)


_UNIT_SERVING_CAPS: dict[str, float] = {
    "g": 250.0,
    "kg": 0.25,
    "ml": 250.0,
    "l": 0.25,
    "pcs": 3.0,
    "slices": 3.0,
}

_DISCRETE_UNITS = {"pcs", "slices"}


def is_supported_chef_input(ingredient: str, unit: str) -> bool:
    return is_supported_food(ingredient) and normalize_unit(unit) in _UNIT_SERVING_CAPS


@dataclass(frozen=True)
class CustomRecipeResult:
    """Generated custom recipe paired with its allocation evaluation and source."""

    evaluation: RecipeEvaluation
    source: str  # "gemini" or "offline"
    preference: str
    model_used: str | None = None
    fallback_reason: str | None = None
    almost_cookable: tuple[RecipeEvaluation, ...] = ()


@dataclass(frozen=True)
class _StockSummary:
    ingredient: str
    total_qty: float
    unit: str
    earliest_expiry: date
    has_urgent: bool


def _summarize_usable_stock(
    batches: Sequence[PantryBatch],
    reference_date: date,
    preference: str,
) -> list[_StockSummary]:
    grouped: dict[tuple[str, str], list[PantryBatch]] = {}
    for batch in batches:
        if batch.expiry_date < reference_date or batch.quantity <= 0:
            continue
        ingredient = normalize_ingredient(batch.ingredient)
        unit = normalize_unit(batch.unit)
        if not is_supported_chef_input(ingredient, unit):
            continue
        if preference == "vegetarian" and ingredient not in _VEGETARIAN_INGREDIENTS:
            continue
        grouped.setdefault((ingredient, unit), []).append(batch)

    summaries: list[_StockSummary] = []
    for (ingredient, unit), ing_batches in grouped.items():
        earliest = min(b.expiry_date for b in ing_batches)
        total_qty = round(sum(b.quantity for b in ing_batches), 6)
        summaries.append(
            _StockSummary(
                ingredient=ingredient,
                total_qty=total_qty,
                unit=unit,
                earliest_expiry=earliest,
                has_urgent=is_urgent(earliest, reference_date),
            )
        )

    summaries.sort(
        key=lambda s: (
            not s.has_urgent,
            s.earliest_expiry,
            s.ingredient,
        )
    )
    by_ingredient: dict[str, _StockSummary] = {}
    for summary in summaries:
        by_ingredient.setdefault(summary.ingredient, summary)
    return list(by_ingredient.values())


def _choose_portion(summary: _StockSummary) -> float:
    cap = _UNIT_SERVING_CAPS[summary.unit]
    if summary.unit == "g" and _CATEGORY_MAP.get(summary.ingredient) in {"aromatic", "dairy"}:
        cap = 60.0

    raw_target = summary.total_qty if summary.has_urgent else min(summary.total_qty, cap * 0.8)
    clamped = min(summary.total_qty, cap, raw_target)

    if summary.unit in _DISCRETE_UNITS:
        if summary.total_qty < 1:
            return round(summary.total_qty, 6)
        whole = max(1, int(round(clamped)))
        return float(min(whole, int(summary.total_qty)))

    return round(clamped, 6)


def _offline_instructions(
    chosen: Sequence[_StockSummary],
    preference: str,
    variant: int = 0,
) -> tuple[str, tuple[str, ...]]:
    names = [item.ingredient.title() for item in chosen]
    categories = {_CATEGORY_MAP.get(item.ingredient, "protein") for item in chosen}
    if names == ["Bread"]:
        return "Skillet Toast", ("Toast the bread in a dry skillet until crisp on both sides.",)

    if len(names) == 1:
        lead = names[0]
    elif len(names) == 2:
        lead = f"{names[0]} & {names[1]}"
    else:
        lead = f"{', '.join(names[:-1])} & {names[-1]}"

    title_styles = {
        "bowl": [f"Zero-Waste {lead} Comfort Bowl", f"Warm {lead} Harvest Bowl"],
        "skillet": [f"Quick {lead} Skillet", f"Pan-Seared {lead} Stir-Fry"],
        "vegetarian": [f"Garden {lead} Medley", f"Herb-Roasted {lead} Plate"],
        "any": (
            [f"{lead} Skillet Hash", f"Chef's {lead} Skillet", f"Home-Style {lead} Pan"]
            if "protein" in categories and "root_veg" in categories
            else [f"Chef's {lead} Medley", f"Quick {lead} Stir-Fry", f"Home-Style {lead} Bowl"]
        ),
    }
    choices = title_styles.get(preference, title_styles["any"])
    title = choices[variant % len(choices)]

    steps: list[str] = []
    root_items = [c.ingredient for c in chosen if _CATEGORY_MAP.get(c.ingredient) == "root_veg"]
    aromatic_items = [c.ingredient for c in chosen if _CATEGORY_MAP.get(c.ingredient) == "aromatic"]
    grain_items = [c.ingredient for c in chosen if _CATEGORY_MAP.get(c.ingredient) == "grain"]
    has_bread = "bread" in categories
    poultry = [c.ingredient for c in chosen if _is_poultry(c.ingredient)]
    eggs = [c.ingredient for c in chosen if c.ingredient in {"egg", "eggs"}]
    protein_items = [
        c.ingredient for c in chosen if c.ingredient in {"paneer", "tofu", "beans", "chickpeas", "moong dal"}
    ]
    leafy_items = [c.ingredient for c in chosen if _CATEGORY_MAP.get(c.ingredient) == "leafy"]
    dairy_items = [c.ingredient for c in chosen if _CATEGORY_MAP.get(c.ingredient) == "dairy"]
    other_items = [
        c.ingredient
        for c in chosen
        if _CATEGORY_MAP.get(c.ingredient) == "veggie"
    ]
    if poultry:
        steps.append(
            f"Cook the {', '.join(poultry)} separately until a food thermometer reads "
            "165°F (74°C) at the thickest part, then add it to the dish."
        )
    if has_bread:
        steps.append("Toast the bread in a dry skillet until crisp, then set it aside.")
    if grain_items:
        steps.append(f"Prepare the {', '.join(grain_items)} first (steam, boil, or warm in a pan).")
    if root_items:
        steps.append(
            f"Dice the {', '.join(root_items)} into bite-sized cubes and pan-roast in a little oil for 8–10 minutes until tender and crisp."
        )
    if aromatic_items or other_items:
        saute_list = aromatic_items + other_items
        steps.append(f"Add chopped {', '.join(saute_list)} and saute for 3–4 minutes until fragrant.")
    if leafy_items:
        steps.append(f"Toss in {', '.join(leafy_items)} and cook for 1–2 minutes until just wilted.")
    if protein_items:
        steps.append(f"Prepare the {', '.join(protein_items)} according to package directions, then fold in.")
    if eggs:
        steps.append("Cook the eggs until the whites and yolks are firm, then add them to the dish.")
    if dairy_items:
        steps.append(f"Finish with {', '.join(dairy_items)} off the heat, season with salt and pepper, and serve warm.")
    else:
        steps.append("Season with salt, pepper, and pantry spices.")
    if has_bread:
        steps.append("Serve the toast alongside the cooked ingredients.")

    return title, tuple(steps)


def _chocolate_toast(summaries: Sequence[_StockSummary], preference: str) -> Recipe | None:
    if preference == "bowl" or summaries[0].ingredient not in {"bread", "chocolate"}:
        return None
    stock = {item.ingredient: item for item in summaries}
    bread = stock.get("bread")
    chocolate = stock.get("chocolate")
    if bread is None or bread.unit != "slices" or chocolate is None:
        return None
    grams_to_unit = unit_conversion("g", chocolate.unit)
    if grams_to_unit is None:
        return None
    slices = min(2, _choose_portion(bread))
    chocolate_quantity = round(min(chocolate.total_qty, 12 * slices * grams_to_unit), 6)
    if chocolate_quantity <= 0:
        return None
    steps = (
        "Toast the bread in a dry skillet until golden on both sides.",
        "Chop the chocolate, scatter it over the warm toast, and cover briefly off the heat to soften.",
        "Spread the softened chocolate over the toast and serve.",
    )
    return Recipe(
        id=f"custom_offline_{preference}",
        name="Chocolate Toast",
        instructions=" ".join(steps),
        ingredients=(
            RecipeIngredient("bread", slices, bread.unit),
            RecipeIngredient("chocolate", chocolate_quantity, chocolate.unit),
        ),
        steps=steps,
        servings=1,
        cook_minutes=5,
    )


def _select_variant_subset(
    summaries: list[_StockSummary],
    variant: int,
) -> list[_StockSummary]:
    if len(summaries) <= 1 or variant == 0:
        return summaries[:4]

    # Always keep the most urgent batch, and rotate secondary ingredients on button clicks
    lead = summaries[0]
    rest = summaries[1:]
    shift = variant % len(rest)
    rotated = rest[shift:] + rest[:shift]
    return [lead, *rotated[:3]]


def _build_offline_almost_cookable(
    summaries: Sequence[_StockSummary],
    batches: Sequence[PantryBatch],
    reference_date: date,
    preference: str,
    limit: int = 3,
) -> tuple[RecipeEvaluation, ...]:
    """Build uncookable expansion ideas pairing current pantry items with 1-2 missing items."""
    if not summaries:
        return ()

    pantry_units = {s.ingredient: s.unit for s in summaries}
    ideas: list[Recipe] = []
    cheese = "vegetarian cheese" if preference == "vegetarian" else "cheese"

    def _unit_for(ing: str) -> str:
        return pantry_units.get(ing, CANONICAL_UNITS.get(ing, PREFERRED_UNITS.get(ing, "g")))

    for item in summaries:
        cat = _CATEGORY_MAP.get(item.ingredient)
        base_qty = _choose_portion(item)

        if item.ingredient == "potato":
            ideas.append(
                Recipe(
                    id=f"idea_potato_curry_{preference}",
                    name="Spiced Potato & Tomato Stir-Fry",
                    instructions="Pan-fry diced potato until golden, then simmer with chopped onion and tomato until tender.",
                    ingredients=(
                        RecipeIngredient("potato", base_qty, item.unit),
                        RecipeIngredient("onion", 1.0, _unit_for("onion")),
                        RecipeIngredient("tomato", 2.0, _unit_for("tomato")),
                    ),
                )
            )
        elif _is_poultry(item.ingredient):
            ideas.append(
                Recipe(
                    id=f"idea_{item.ingredient}_rice_{preference}",
                    name=f"Garlic {item.ingredient.title()} Rice Bowl",
                    instructions=(
                        f"Cook the {item.ingredient} with garlic until a food thermometer reads "
                        "165°F (74°C) at the thickest part, then serve over steamed rice."
                    ),
                    ingredients=(
                        RecipeIngredient(item.ingredient, base_qty, item.unit),
                        RecipeIngredient("rice", 150.0, _unit_for("rice")),
                        RecipeIngredient("garlic", 2.0, _unit_for("garlic")),
                    ),
                )
            )
        elif cat == "bread":
            ideas.append(
                Recipe(
                    id=f"idea_garlic_toast_{preference}",
                    name="Quick Cheese and Garlic Toast",
                    instructions="Toast the bread, then top with minced garlic and cheese and heat until the cheese melts.",
                    ingredients=(
                        RecipeIngredient("bread", base_qty, item.unit),
                        RecipeIngredient(cheese, 40.0, _unit_for(cheese)),
                        RecipeIngredient("garlic", 1.0, _unit_for("garlic")),
                    ),
                )
            )
        elif cat == "grain":
            ideas.append(
                Recipe(
                    id=f"idea_{item.ingredient}_melt_{preference}",
                    name=f"Cheesy {item.ingredient.title()} Bake",
                    instructions=f"Combine {item.ingredient} with garlic and melted cheese until golden and bubbly.",
                    ingredients=(
                        RecipeIngredient(item.ingredient, base_qty, item.unit),
                        RecipeIngredient(cheese, 50.0, _unit_for(cheese)),
                        RecipeIngredient("garlic", 1.0, _unit_for("garlic")),
                    ),
                )
            )
        elif cat in ("protein", "root_veg", "veggie", "leafy", "aromatic"):
            companion_a = "onion" if item.ingredient != "onion" else "tomato"
            companion_b = "rice" if preference == "bowl" else cheese
            instructions = (
                f"Prepare {item.ingredient} according to ingredient-specific cooking instructions. "
                f"Cook {companion_a} in a skillet, then combine with {item.ingredient} and prepared {companion_b}."
            )
            ideas.append(
                Recipe(
                    id=f"idea_{item.ingredient}_{companion_b}_{preference}",
                    name=f"{item.ingredient.title()} & {companion_b.title()} Skillet",
                    instructions=instructions,
                    ingredients=(
                        RecipeIngredient(item.ingredient, base_qty, item.unit),
                        RecipeIngredient(companion_a, 1.0 if _unit_for(companion_a) == "pcs" else 80.0, _unit_for(companion_a)),
                        RecipeIngredient(companion_b, 150.0 if companion_b == "rice" else 40.0, _unit_for(companion_b)),
                    ),
                )
            )

    evaluated: list[RecipeEvaluation] = []
    seen_names: set[str] = set()
    for recipe in ideas:
        if recipe.name in seen_names:
            continue
        try:
            ev = plan_recipe_allocations(recipe, batches, reference_date)
        except UnitMismatchError:
            continue
        # Must use at least one ingredient currently in the pantry and still have shortages
        uses_pantry_item = len(ev.shortages) < len(recipe.ingredients)
        if not ev.cookable and uses_pantry_item:
            seen_names.add(recipe.name)
            evaluated.append(ev)
        if len(evaluated) >= limit:
            break

    return tuple(evaluated)


def synthesize_offline_recipe(
    batches: Sequence[PantryBatch],
    reference_date: date,
    preference: str = "any",
    variant: int = 0,
    fallback_reason: str | None = None,
) -> CustomRecipeResult | None:
    """Build a cookable custom recipe purely in Python from usable stock."""
    norm_pref = preference if preference in PREFERENCE_OPTIONS else "any"
    summaries = _summarize_usable_stock(batches, reference_date, norm_pref)
    if not summaries:
        return None

    recipe = _chocolate_toast(summaries, norm_pref)
    if recipe is None:
        savory_stock = [item for item in summaries if _CATEGORY_MAP.get(item.ingredient) != "sweet"]
        if not savory_stock:
            return None
        chosen = _select_variant_subset(savory_stock, variant)
        ingredients = tuple(
            RecipeIngredient(
                ingredient=item.ingredient,
                quantity=_choose_portion(item),
                unit=item.unit,
            )
            for item in chosen
        )
        title, steps = _offline_instructions(chosen, norm_pref, variant=variant)
        recipe = Recipe(
            id=f"custom_offline_{norm_pref}",
            name=title,
            instructions=" ".join(steps),
            ingredients=ingredients,
            steps=steps,
        )
    evaluation = plan_recipe_allocations(recipe, batches, reference_date)
    if not evaluation.cookable:
        return None
    almost_cookable = _build_offline_almost_cookable(
        summaries, batches, reference_date, norm_pref
    )
    return CustomRecipeResult(
        evaluation=evaluation,
        source="offline",
        preference=norm_pref,
        fallback_reason=fallback_reason,
        almost_cookable=almost_cookable,
    )


def _gemini_quantity(value: object, unit: str) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        quantity = float(value)
    except OverflowError:
        return None
    if not math.isfinite(quantity) or quantity <= 0:
        return None
    if unit in _DISCRETE_UNITS and not quantity.is_integer():
        return None
    if round(quantity, 6) != quantity:
        return None
    return quantity


def _gemini_text(value: object, limit: int) -> str:
    return value.strip() if isinstance(value, str) and len(value) <= limit else ""


def _parse_gemini_recipe(
    data: dict[str, Any],
    summaries_by_ing: dict[str, _StockSummary],
    preference: str,
) -> Recipe | None:
    name = _gemini_text(data.get("name"), 120)
    instructions = _gemini_text(data.get("instructions"), 2500)
    raw_ingredients = data.get("ingredients")
    if not name or not instructions or not isinstance(raw_ingredients, list) or not 1 <= len(raw_ingredients) <= 20:
        return None

    parsed_ingredients: list[RecipeIngredient] = []
    seen: set[str] = set()
    for entry in raw_ingredients:
        if not isinstance(entry, dict):
            return None
        ing = normalize_ingredient(_gemini_text(entry.get("ingredient"), 160))
        unit = normalize_unit(_gemini_text(entry.get("unit"), 32))
        summary = summaries_by_ing.get(ing)
        if ing in _IGNORABLE_PANTRY_STAPLES and summary is None:
            continue
        if summary is None or ing in seen or _is_poultry(ing) or unit != summary.unit:
            return None
        qty = _gemini_quantity(entry.get("quantity"), unit)
        if qty is None or qty > summary.total_qty:
            return None

        seen.add(ing)
        parsed_ingredients.append(
            RecipeIngredient(ingredient=ing, quantity=qty, unit=unit)
        )

    if not parsed_ingredients:
        return None

    return Recipe(
        id=f"custom_gemini_{preference}",
        name=name,
        instructions=instructions,
        ingredients=tuple(parsed_ingredients),
    )


def _parse_gemini_almost_cookable(
    raw_list: Any,
    summaries_by_ing: dict[str, _StockSummary],
    batches: Sequence[PantryBatch],
    reference_date: date,
    preference: str,
) -> tuple[RecipeEvaluation, ...]:
    if not isinstance(raw_list, list):
        return ()

    results: list[RecipeEvaluation] = []
    for idx, entry in enumerate(raw_list[:3]):
        if not isinstance(entry, dict):
            continue
        name = _gemini_text(entry.get("name"), 120)
        instructions = _gemini_text(entry.get("instructions"), 2500)
        raw_ings = entry.get("ingredients")
        if not name or not instructions or not isinstance(raw_ings, list) or not 1 <= len(raw_ings) <= 20:
            continue

        parsed_ings: list[RecipeIngredient] = []
        seen: set[str] = set()
        valid = True
        for item in raw_ings:
            if not isinstance(item, dict):
                valid = False
                break
            ing = normalize_ingredient(_gemini_text(item.get("ingredient"), 160))
            if ing in _IGNORABLE_PANTRY_STAPLES:
                continue
            if not is_supported_food(ing) or ing in seen or _is_poultry(ing):
                valid = False
                break
            if preference == "vegetarian" and ing not in _VEGETARIAN_INGREDIENTS:
                valid = False
                break
            summary = summaries_by_ing.get(ing)
            unit = normalize_unit(_gemini_text(item.get("unit"), 32))
            expected = summary.unit if summary is not None else CANONICAL_UNITS.get(ing, unit)
            qty = _gemini_quantity(item.get("quantity"), unit)
            if not unit or unit != expected or qty is None:
                valid = False
                break
            seen.add(ing)
            parsed_ings.append(RecipeIngredient(ing, qty, unit))

        if not valid or not parsed_ings:
            continue

        recipe = Recipe(
            id=f"idea_gemini_{preference}_{idx}",
            name=name,
            instructions=instructions,
            ingredients=tuple(parsed_ings),
        )
        try:
            ev = plan_recipe_allocations(recipe, batches, reference_date)
        except UnitMismatchError:
            continue
        if 1 <= len(ev.shortages) <= 2 and len(ev.shortages) < len(recipe.ingredients):
            results.append(ev)

    return tuple(results)


def generate_custom_recipe(
    batches: Sequence[PantryBatch],
    reference_date: date,
    preference: str = "any",
    api_key: str | None = None,
    gemini_caller: Callable[[str, str, str], dict[str, Any]] | None = None,
    variant: int = 0,
) -> CustomRecipeResult | None:
    """Generate a custom recipe via Gemini API when configured/online, else offline fallback."""
    norm_pref = preference if preference in PREFERENCE_OPTIONS else "any"
    summaries = _summarize_usable_stock(batches, reference_date, norm_pref)
    if not summaries:
        return None

    resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    fallback_reason: str | None = None

    online_stock = {
        s.ingredient: s for s in summaries if not _is_poultry(s.ingredient) and len(s.ingredient) <= 160
    }
    if resolved_key and not online_stock:
        fallback_reason = "No eligible ingredients for Gemini generation"
    if resolved_key and online_stock:
        summaries_by_ing = online_stock
        stock_lines = [
            f"- {s.ingredient}: {s.total_qty:g} {s.unit} "
            f"(earliest expiry in {(s.earliest_expiry - reference_date).days} days)"
            for s in summaries_by_ing.values()
        ]
        prompt = (
            "Create ONE cookable home-cooked recipe using ingredients ONLY from the pantry list below, "
            "AND up to TWO 'almost_cookable' ideas that combine items from the pantry list with 1-2 extra "
            "common ingredients the user does not have yet. "
            "Use the exact ingredient names and units given. Do not suggest any poultry. "
            "Use only ingredients that make sense together and use preparation methods appropriate "
            "to each ingredient, such as toasting sliced bread. You can leave out unrelated stock. "
            "Prioritize ingredients with fewer days until expiry, keep cookable quantities <= available stock, "
            "use whole numbers for 'pcs' or 'slices', and do NOT include salt, oil, pepper, or water "
            "in any ingredients list (mention seasonings only in instructions). "
            f"Style preference: {PREFERENCE_OPTIONS[norm_pref]} (variation #{variant + 1}).\n"
            "Available pantry stock:\n"
            + "\n".join(stock_lines)
            + "\nRespond with valid JSON matching: "
            '{"name": string, "instructions": string, '
            '"ingredients": [{"ingredient": string, "quantity": number, "unit": string}], '
            '"almost_cookable": [{"name": string, "instructions": string, '
            '"ingredients": [{"ingredient": string, "quantity": number, "unit": string}]}]}.'
        )
        try:
            call_result = call_gemini_with_model_fallback(
                prompt=prompt,
                api_key=resolved_key,
                single_model_caller=gemini_caller,
            )
            recipe = _parse_gemini_recipe(call_result.payload, summaries_by_ing, norm_pref)
            if recipe is not None:
                evaluation = plan_recipe_allocations(recipe, batches, reference_date)
                if evaluation.cookable:
                    almost = _parse_gemini_almost_cookable(
                        call_result.payload.get("almost_cookable"),
                        summaries_by_ing,
                        batches,
                        reference_date,
                        norm_pref,
                    )
                    if not almost:
                        almost = _build_offline_almost_cookable(
                            summaries, batches, reference_date, norm_pref
                        )
                    return CustomRecipeResult(
                        evaluation=evaluation,
                        source="gemini",
                        preference=norm_pref,
                        model_used=call_result.model,
                        almost_cookable=almost,
                    )
            fallback_reason = "Gemini response did not match pantry stock"
        except GeminiAllModelsFailedError as exc:
            fallback_reason = exc.last_reason
            logger.warning("Gemini API fallback (%s) after trying %s", fallback_reason, exc.attempts)

    return synthesize_offline_recipe(
        batches,
        reference_date,
        norm_pref,
        variant=variant,
        fallback_reason=fallback_reason,
    )

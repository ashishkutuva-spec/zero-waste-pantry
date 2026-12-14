"""Tests for dynamic custom recipe synthesis, Gemini fallback, and Flask cook flow."""

from __future__ import annotations

import re
import sqlite3
import urllib.error
from datetime import date, timedelta
from pathlib import Path

import pytest

from app import create_app
from engine.custom_chef import generate_custom_recipe, synthesize_offline_recipe
from pantry.models import PantryBatch
from pantry.storage import PantryRepository


def _recipe_token(html: str) -> str:
    match = re.search(r'name="recipe_token" value="([^"]+)"', html)
    assert match is not None
    return match[1]


def test_arbitrary_ingredient_like_potato_generates_cookable_recipe(
    reference_date: date,
) -> None:
    batches = [
        PantryBatch(1, "potato", 300, "g", reference_date + timedelta(days=1), "t"),
        PantryBatch(2, "potato", 500, "g", reference_date - timedelta(days=1), "t"),
    ]
    result = synthesize_offline_recipe(batches, reference_date, preference="any")
    assert result is not None
    assert result.source == "offline"
    assert result.evaluation.cookable is True
    assert "Potato" in result.evaluation.recipe.name
    assert result.evaluation.recipe.ingredients[0].ingredient == "potato"
    # Should never exceed usable stock (300 g), and skips expired batch #2
    assert result.evaluation.recipe.ingredients[0].quantity <= 300
    assert all(d.batch_id == 1 for d in result.evaluation.deductions)
    assert "expiring tomorrow" in result.evaluation.reason


def test_discrete_units_use_whole_numbers_and_variants_rotate(
    reference_date: date,
) -> None:
    batches = [
        PantryBatch(1, "spinach", 80, "g", reference_date + timedelta(days=1), "t"),
        PantryBatch(2, "potato", 3, "pcs", reference_date + timedelta(days=10), "t"),
        PantryBatch(3, "eggs", 2, "pcs", reference_date + timedelta(days=5), "t"),
    ]
    r0 = synthesize_offline_recipe(batches, reference_date, preference="any", variant=0)
    r1 = synthesize_offline_recipe(batches, reference_date, preference="any", variant=1)
    assert r0 is not None and r1 is not None
    for req in r0.evaluation.recipe.ingredients:
        if req.unit == "pcs":
            assert req.quantity == int(req.quantity)
    assert r0.evaluation.recipe.name != r1.evaluation.recipe.name


@pytest.mark.parametrize("legacy_spelling", [False, True], ids=["pantry-form", "legacy-row"])
def test_offline_route_skips_non_food_and_makes_chocolate_toast(
    db_path: Path, reference_date: date, legacy_spelling: bool
) -> None:
    repo = PantryRepository(db_path)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()

    def add_batch(ingredient, quantity, unit, days):
        response = client.post("/batches/add", data={
            "ingredient": ingredient,
            "quantity": quantity,
            "unit": unit,
            "expiry_date": (reference_date + timedelta(days=days)).isoformat(),
        })
        assert response.status_code == 302

    add_batch("bread", 3, "slices", 1)
    if legacy_spelling:
        # Simulate a row persisted before the alias existed.
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """INSERT INTO batches (ingredient, quantity, unit, expiry_date, created_at)
                   VALUES ('chocalate', 200, 'g', ?, '2026-12-01T00:00:00Z')""",
                ((reference_date + timedelta(days=2)).isoformat(),),
            )
    else:
        add_batch("chocalate", 200, "g", 2)
    add_batch("PS5", 8, "kg", 0)

    recipes = client.get("/recipes").get_data(as_text=True)
    variant = re.search(r'name="variant" value="([^"]+)"', recipes)
    assert variant is not None
    page = client.post("/recipes/generate", data={"source": "offline", "variant": variant[1]})
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Pantry Chef skipped ps5" in html
    assert "Chocolate Toast" in html
    assert "2 slices" in html and "24 g" in html
    assert '<ol class="recipe-steps">' in html
    assert "Toast the bread in a dry skillet" in html
    assert "scatter it over the warm toast, and cover briefly off the heat to soften" in html
    assert "8 kg" not in html and "chocalate" not in html

    cooked = client.post("/recipes/custom/cook", data={"recipe_token": _recipe_token(html)})
    assert cooked.status_code == 302
    chocolate = "chocalate" if legacy_spelling else "chocolate"
    assert {batch.ingredient: (batch.quantity, batch.unit) for batch in repo.list_batches()} == {
        "ps5": (8, "kg"), "bread": (1, "slices"), chocolate: (176, "g"),
    }


def test_unknown_stock_does_not_trigger_online_generation(reference_date):
    batches = [PantryBatch(1, "ps5", 8, "kg", reference_date, "t")]

    def unexpected_call(*_):
        pytest.fail("Gemini must not receive unrecognized inventory")

    assert generate_custom_recipe(
        batches, reference_date, api_key="test-key", gemini_caller=unexpected_call
    ) is None


def test_vegetarian_filter_excludes_eggs_and_prioritizes_expiring_items(
    reference_date: date,
) -> None:
    batches = [
        PantryBatch(1, "eggs", 4, "pcs", reference_date, "t"),
        PantryBatch(2, "potato", 200, "g", reference_date + timedelta(days=2), "t"),
        PantryBatch(3, "spinach", 100, "g", reference_date + timedelta(days=1), "t"),
    ]
    result = synthesize_offline_recipe(batches, reference_date, preference="vegetarian")
    assert result is not None
    ings = {i.ingredient for i in result.evaluation.recipe.ingredients}
    assert "eggs" not in ings
    assert {"spinach", "potato"} == ings
    assert result.evaluation.recipe.ingredients[0].ingredient == "spinach"


def test_gemini_success_and_automatic_offline_fallback(
    reference_date: date,
) -> None:
    batches = [
        PantryBatch(1, "potato", 250, "g", reference_date + timedelta(days=1), "t"),
        PantryBatch(2, "spinach", 80, "g", reference_date + timedelta(days=2), "t"),
    ]

    def fake_gemini_ok(prompt: str, api_key: str, model: str) -> dict[str, object]:
        assert "potato" in prompt
        return {
            "name": "Crispy Garlic-Free Potato Spinach Hash",
            "instructions": "Dice potato, crisp in pan, fold in spinach.",
            "ingredients": [
                {"ingredient": "potato", "quantity": 200, "unit": "g"},
                {"ingredient": "spinach", "quantity": 80, "unit": "g"},
            ],
        }

    ok_result = generate_custom_recipe(
        batches,
        reference_date,
        preference="skillet",
        api_key="test-key",
        gemini_caller=fake_gemini_ok,
    )
    assert ok_result is not None
    assert ok_result.source == "gemini"
    assert ok_result.evaluation.recipe.name == "Crispy Garlic-Free Potato Spinach Hash"
    assert ok_result.evaluation.cookable is True

    def fake_gemini_down(prompt: str, api_key: str, model: str) -> dict[str, object]:
        raise urllib.error.URLError("offline")

    fallback_result = generate_custom_recipe(
        batches,
        reference_date,
        preference="skillet",
        api_key="test-key",
        gemini_caller=fake_gemini_down,
    )
    assert fallback_result is not None
    assert fallback_result.source == "offline"
    assert fallback_result.evaluation.cookable is True

    def fake_gemini_over_stock(prompt: str, api_key: str, model: str) -> dict[str, object]:
        return {
            "name": "Impossible Feast",
            "instructions": "Cook 5kg potatoes.",
            "ingredients": [
                {"ingredient": "potato", "quantity": 5000, "unit": "g"},
                {"ingredient": "salt", "quantity": 5, "unit": "g"},
            ],
        }

    rejected_gemini = generate_custom_recipe(
        batches,
        reference_date,
        preference="any",
        api_key="test-key",
        gemini_caller=fake_gemini_over_stock,
    )
    assert rejected_gemini is not None
    assert rejected_gemini.source == "offline"
    assert rejected_gemini.fallback_reason == "Gemini response did not match pantry stock"

    def fake_gemini_unknown_ing(prompt: str, api_key: str, model: str) -> dict[str, object]:
        return {
            "name": "Missing Lobster",
            "instructions": "Cook lobster.",
            "ingredients": [{"ingredient": "lobster", "quantity": 200, "unit": "g"}],
        }

    unknown_fallback = generate_custom_recipe(
        batches,
        reference_date,
        preference="any",
        api_key="test-key",
        gemini_caller=fake_gemini_unknown_ing,
    )
    assert unknown_fallback is not None
    assert unknown_fallback.source == "offline"
    assert unknown_fallback.fallback_reason == "Gemini response did not match pantry stock"

    attempts: list[str] = []

    def fake_gemini_404_then_ok(prompt: str, api_key: str, model: str) -> dict[str, object]:
        attempts.append(model)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(
                url="https://example.com",
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=None,
            )
        return {
            "name": "Fallback Model Potato Bowl",
            "instructions": "Roast potato and wilt spinach.",
            "ingredients": [{"ingredient": "potato", "quantity": 200, "unit": "g"}],
        }

    retry_ok = generate_custom_recipe(
        batches,
        reference_date,
        preference="bowl",
        api_key="test-key",
        gemini_caller=fake_gemini_404_then_ok,
    )
    assert retry_ok is not None
    assert retry_ok.source == "gemini"
    assert retry_ok.model_used == attempts[1]
    assert len(attempts) == 2

    traffic_attempts: list[str] = []

    def fake_gemini_429_503_then_ok(prompt: str, api_key: str, model: str) -> dict[str, object]:
        traffic_attempts.append(model)
        if len(traffic_attempts) == 1:
            raise urllib.error.HTTPError("https://example.com", 429, "Too Many Requests", None, None)  # type: ignore[arg-type]
        if len(traffic_attempts) == 2:
            raise urllib.error.HTTPError("https://example.com", 503, "Service Unavailable", None, None)  # type: ignore[arg-type]
        return {
            "name": "Third-Model Potato Skillet",
            "instructions": "Crisp potatoes and wilt spinach.",
            "ingredients": [{"ingredient": "potato", "quantity": 200, "unit": "g"}],
        }

    traffic_ok = generate_custom_recipe(
        batches,
        reference_date,
        preference="skillet",
        api_key="test-key",
        gemini_caller=fake_gemini_429_503_then_ok,
    )
    assert traffic_ok is not None
    assert traffic_ok.source == "gemini"
    assert traffic_ok.model_used == traffic_attempts[2]
    assert len(traffic_attempts) == 3


def test_cook_custom_recipe_via_flask_deducts_sqlite_atomically(
    db_path: Path, reference_date: date
) -> None:
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()

    # Add potato (not in curated recipes.json!)
    client.post(
        "/batches/add",
        data={
            "ingredient": "potato",
            "quantity": "200",
            "unit": "g",
            "expiry_date": (reference_date + timedelta(days=1)).isoformat(),
        },
    )

    page = client.get("/recipes?style=bowl")
    html = page.data.decode("utf-8")
    assert page.status_code == 200
    assert "Offline Pantry Chef" in html
    assert "Zero-Waste Potato Comfort Bowl" in html
    assert "Uses potato expiring tomorrow" in html

    cook_resp = client.post(
        "/recipes/custom/cook",
        data={"style": "bowl", "recipe_token": _recipe_token(html)},
        follow_redirects=True,
    )
    assert cook_resp.status_code == 200
    assert b"Cooked custom recipe Zero-Waste Potato Comfort Bowl!" in cook_resp.data

    repo = PantryRepository(db_path)
    assert repo.list_batches() == []


def test_added_ingredients_generate_almost_cookable_ideas_in_needs_more_section(
    db_path: Path, reference_date: date
) -> None:
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()

    client.post(
        "/batches/add",
        data={
            "ingredient": "potato",
            "quantity": "200",
            "unit": "g",
            "expiry_date": (reference_date + timedelta(days=2)).isoformat(),
        },
    )

    page = client.get("/recipes")
    html = page.data.decode("utf-8")
    assert page.status_code == 200
    assert "Custom Ideas Using Your Pantry" in html
    assert "Spiced Potato &amp; Tomato Stir-Fry" in html
    assert "in your pantry" in html
    assert "missing 1 pcs" in html


def test_gemini_almost_cookable_ideas_parsed_and_filtered(
    reference_date: date,
) -> None:
    batches = [
        PantryBatch(1, "potato", 250, "g", reference_date + timedelta(days=1), "t"),
        PantryBatch(2, "ps5", 8, "kg", reference_date, "t"),
    ]

    def fake_gemini_with_ideas(prompt: str, api_key: str, model: str) -> dict[str, object]:
        assert "ps5" not in prompt
        return {
            "name": "Pan-Roasted Potatoes",
            "instructions": "Dice and pan-roast potatoes.",
            "ingredients": [{"ingredient": "potato", "quantity": 200, "unit": "g"}],
            "almost_cookable": [
                {
                    "name": "Loaded Potato Cheese Melt",
                    "instructions": "Roast potatoes and melt cheese on top.",
                    "ingredients": [
                        {"ingredient": "potato", "quantity": 200, "unit": "g"},
                        {"ingredient": "cheese", "quantity": 50, "unit": "g"},
                    ],
                },
                {
                    "name": "Potato With Electronics",
                    "instructions": "Add a PS5 to the potatoes.",
                    "ingredients": [
                        {"ingredient": "potato", "quantity": 200, "unit": "g"},
                        {"ingredient": "ps5", "quantity": 8, "unit": "kg"},
                    ],
                },
            ],
        }

    result = generate_custom_recipe(
        batches,
        reference_date,
        preference="any",
        api_key="test-key",
        gemini_caller=fake_gemini_with_ideas,
    )
    assert result is not None
    assert result.source == "gemini"
    assert len(result.almost_cookable) == 1
    idea = result.almost_cookable[0]
    assert idea.recipe.name == "Loaded Potato Cheese Melt"
    assert [(s.ingredient, s.missing, s.unit) for s in idea.shortages] == [("cheese", 50, "g")]


@pytest.mark.parametrize("quantity, unit", [(float("nan"), "g"), (True, "g"), (2, "kg")])
def test_invalid_gemini_quantities_and_units_use_offline_fallback(reference_date, quantity, unit):
    batch = PantryBatch(1, "potato", 250, "g", reference_date, "t")

    def malformed(prompt, api_key, model):
        return {
            "name": "Broken potato recipe",
            "instructions": "Cook potato.",
            "ingredients": [{"ingredient": "potato", "quantity": quantity, "unit": unit}],
        }

    result = generate_custom_recipe([batch], reference_date, api_key="test", gemini_caller=malformed)
    assert result is not None
    assert result.source == "offline"


def test_non_object_gemini_payload_falls_back(reference_date):
    batch = PantryBatch(1, "potato", 250, "g", reference_date, "t")
    result = generate_custom_recipe(
        [batch], reference_date, api_key="test", gemini_caller=lambda *_: []
    )
    assert result is not None and result.source == "offline"


def test_poultry_alias_is_excluded_from_vegetarian_and_cooks_with_temperature(reference_date):
    batch = PantryBatch(1, "chicken breast", 250, "g", reference_date, "t")
    assert synthesize_offline_recipe([batch], reference_date, preference="vegetarian") is None
    recipe = synthesize_offline_recipe([batch], reference_date)
    assert recipe is not None
    assert "165°F (74°C)" in recipe.evaluation.recipe.instructions


def test_older_custom_recipe_form_logs_that_recipe_only_once(db_path, reference_date):
    repo = PantryRepository(db_path)
    repo.add_batch("eggs", 6, "pcs", reference_date)
    repo.add_batch("potato", 500, "g", reference_date)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    old_page = client.get("/recipes?style=vegetarian").get_data(as_text=True)
    new_page = client.get("/recipes?style=any").get_data(as_text=True)
    assert _recipe_token(old_page) != _recipe_token(new_page)

    form = {"style": "vegetarian", "recipe_token": _recipe_token(old_page)}
    assert client.post("/recipes/custom/cook", data=form).status_code == 302
    repeated = client.post("/recipes/custom/cook", data=form)
    assert repeated.status_code == 409
    assert b"already been logged" in repeated.data
    assert [(item.ingredient, item.quantity) for item in repo.list_batches()] == [
        ("eggs", 6), ("potato", 250)
    ]

"""Flask route and end-to-end integration tests including restart persistence."""

from __future__ import annotations

import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from threading import Barrier

from app import create_app
from engine.custom_chef import generate_custom_recipe
from pantry.storage import PantryRepository


def _saved_cook_form(body: str, recipe_id: str) -> dict[str, str]:
    match = re.search(
        rf'action="/recipes/{recipe_id}/cook">.*?name="cook_token" value="([^"]+)"',
        body,
        re.DOTALL,
    )
    assert match is not None
    return {"cook_token": match[1]}


def test_add_duplicate_batches_and_reject_invalid_quantity(
    db_path: Path, reference_date: date
) -> None:
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()

    r1 = client.post(
        "/batches/add",
        data={
            "ingredient": "spinach",
            "quantity": "80",
            "unit": "g",
            "expiry_date": (reference_date + timedelta(days=1)).isoformat(),
        },
        follow_redirects=True,
    )
    assert r1.status_code == 200
    assert b"80 g spinach" in r1.data

    r2 = client.post(
        "/batches/add",
        data={
            "ingredient": "spinach",
            "quantity": "100",
            "unit": "g",
            "expiry_date": (reference_date + timedelta(days=7)).isoformat(),
        },
        follow_redirects=True,
    )
    assert r2.status_code == 200
    assert b"80 g" in r2.data
    assert b"100 g" in r2.data

    bad = client.post(
        "/batches/add",
        data={
            "ingredient": "spinach",
            "quantity": "0",
            "unit": "g",
            "expiry_date": reference_date.isoformat(),
        },
    )
    assert bad.status_code == 400
    assert b"greater than zero" in bad.data


def test_edit_and_delete_batch_routes_and_404(
    db_path: Path, reference_date: date
) -> None:
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()

    client.post(
        "/batches/add",
        data={
            "ingredient": "eggs",
            "quantity": "2",
            "unit": "pcs",
            "expiry_date": (reference_date + timedelta(days=5)).isoformat(),
        },
    )

    edited = client.post(
        "/batches/1/edit",
        data={
            "quantity": "4",
            "unit": "pcs",
            "expiry_date": (reference_date + timedelta(days=6)).isoformat(),
        },
        follow_redirects=True,
    )
    assert edited.status_code == 200
    assert b"4 pcs" in edited.data

    missing = client.get("/batches/999/edit")
    assert missing.status_code == 404

    deleted = client.post("/batches/1/delete", data={"next": "pantry"}, follow_redirects=True)
    assert deleted.status_code == 200
    assert b"Removed batch #1" in deleted.data


def test_acceptance_workflow_cook_and_restart_persistence(
    db_path: Path, reference_date: date
) -> None:
    app1 = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client1 = app1.test_client()

    seed_items = [
        ("spinach", "80", "g", reference_date + timedelta(days=1)),
        ("spinach", "100", "g", reference_date + timedelta(days=7)),
        ("eggs", "2", "pcs", reference_date + timedelta(days=5)),
        ("spinach", "50", "g", reference_date - timedelta(days=2)),
    ]
    for ing, qty, unit, exp in seed_items:
        resp = client1.post(
            "/batches/add",
            data={
                "ingredient": ing,
                "quantity": qty,
                "unit": unit,
                "expiry_date": exp.isoformat(),
            },
        )
        assert resp.status_code == 302

    # Dashboard shows both active batches and expired batch separately
    dash = client1.get("/dashboard")
    assert dash.status_code == 200
    assert b"Expiring soon" in dash.data
    assert b"Expired stock" in dash.data
    assert b"80 g of spinach" in dash.data
    assert b"/recipes#recipe-spinach_omelette" in dash.data

    # Recipes screen ranks Spinach Omelette first with reason
    recipes_page = client1.get("/recipes")
    body = recipes_page.data.decode("utf-8")
    assert recipes_page.status_code == 200
    assert "Uses spinach expiring tomorrow" in body
    assert body.index("Spinach Omelette") < body.index("Plain Omelette")
    assert "6 min cook time" in body
    assert 'class="recipe-steps"' in body
    assert 'id="recipe-spinach_omelette"' in body

    cook_resp = client1.post(
        "/recipes/spinach_omelette/cook",
        data=_saved_cook_form(body, "spinach_omelette"),
        follow_redirects=True,
    )
    assert cook_resp.status_code == 200
    assert b"Cooked Spinach Omelette!" in cook_resp.data

    # A different confirmation, rendered before the stock changed, sees the shortage.
    retry_cook = client1.post(
        "/recipes/plain_omelette/cook", data=_saved_cook_form(body, "plain_omelette")
    )
    assert retry_cook.status_code == 409
    assert b"Cannot cook Plain Omelette" in retry_cook.data

    # Simulate restarting the Flask app on the same SQLite database
    app2 = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client2 = app2.test_client()

    dash_after = client2.get("/dashboard").data.decode("utf-8")
    assert "60 g" in dash_after
    assert "50 g" in dash_after

    recipes_after = client2.get("/recipes").data.decode("utf-8")
    assert "Missing 60 g spinach, 2 pcs eggs" in recipes_after


def test_tiny_quantity_shows_error_and_preserves_existing_precision(db_path, reference_date):
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    form = {"ingredient": "spinach", "unit": "g", "expiry_date": reference_date.isoformat()}
    bad = client.post("/batches/add", data={**form, "quantity": "0.0000001"})
    assert bad.status_code == 400
    assert b'id="quantity-error"' in bad.data
    good = client.post("/batches/add", data={**form, "quantity": "0.000001"})
    assert good.status_code == 302
    assert PantryRepository(db_path).list_batches()[0].quantity == 0.000001


def test_concurrent_cooks_return_success_and_stock_conflict(db_path, reference_date):
    repo = PantryRepository(db_path)
    repo.add_batch("eggs", 2, "pcs", reference_date)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    start = Barrier(2, timeout=5)

    def submit():
        with app.test_client() as client:
            page = client.get("/recipes").get_data(as_text=True)
            form = _saved_cook_form(page, "plain_omelette")
            start.wait()
            return client.post("/recipes/plain_omelette/cook", data=form).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit)
        second = pool.submit(submit)
        assert sorted([first.result(), second.result()]) == [302, 409]
    assert repo.list_batches() == []


def test_saved_cook_confirmation_is_bound_to_one_recipe_and_cannot_be_replayed(
    db_path, reference_date
):
    repo = PantryRepository(db_path)
    eggs = repo.add_batch("Egg", 4, "pieces", reference_date)
    repo.add_batch("Tomatoes", 1, "pc", reference_date)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    page = client.get("/recipes").get_data(as_text=True)
    form = _saved_cook_form(page, "plain_omelette")

    assert client.post("/recipes/tomato_egg_scramble/cook", data=form).status_code == 409
    assert client.post("/recipes/plain_omelette/cook").status_code == 409
    assert repo.get_batch(eggs.id).quantity == 4

    assert client.post("/recipes/plain_omelette/cook", data=form).status_code == 302
    retry = client.post("/recipes/plain_omelette/cook", data=form)
    assert retry.status_code == 409
    assert b"This recipe has already been logged" in retry.data
    assert repo.get_batch(eggs.id).quantity == 2

    fresh_page = client.get("/recipes").get_data(as_text=True)
    fresh = _saved_cook_form(fresh_page, "plain_omelette")
    assert client.post("/recipes/plain_omelette/cook", data=fresh).status_code == 302
    assert [batch.ingredient for batch in repo.list_batches()] == ["tomato"]


def test_dashboard_points_to_offline_chef_for_uncatalogued_urgent_stock(db_path, reference_date):
    repo = PantryRepository(db_path)
    repo.add_batch("zucchini", 80, "g", reference_date)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    dashboard = client.get("/dashboard").data
    assert b"80 g of zucchini" in dashboard
    assert b"/recipes#pantry-chef" in dashboard
    recipes_page = client.get("/recipes").data
    assert b"Zucchini Medley" in recipes_page
    assert b'aria-describedby="chef-style-scope"' in recipes_page


def test_existing_inventory_remains_editable_and_matchable(db_path, reference_date):
    repo = PantryRepository(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """INSERT INTO batches (ingredient, quantity, unit, expiry_date, created_at)
               VALUES (?, ?, ?, ?, '2026-12-01T00:00:00Z')""",
            [
                ("egg", 2, "pcs", reference_date.isoformat()),
                ("egg", 50, "g", (reference_date + timedelta(days=1)).isoformat()),
                ("paneer", 1, "pcs", reference_date.isoformat()),
            ],
        )

    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    page = client.get("/recipes").get_data(as_text=True)
    form = _saved_cook_form(page, "plain_omelette")
    assert client.post("/recipes/plain_omelette/cook", data=form).status_code == 302
    assert repo.get_batch(2).quantity == 50
    assert repo.update_batch(2, 40, "g", reference_date).quantity == 40
    assert repo.update_batch(3, 2, "pcs", reference_date).quantity == 2


def test_removed_batch_can_be_restored_once(db_path, reference_date):
    repo = PantryRepository(db_path)
    batch = repo.add_batch("spinach", 80, "g", reference_date)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    removal = client.post(f"/batches/{batch.id}/delete", follow_redirects=True)
    match = re.search(rb'name="undo_token" value="([^"]+)"', removal.data)
    assert match is not None
    assert repo.list_batches() == []
    undo = {"undo_token": match[1].decode(), "next": "pantry"}
    restored = client.post("/batches/restore", data=undo, follow_redirects=True)
    assert b"Restored spinach" in restored.data
    assert repo.list_batches() == [batch]
    repeated = client.post("/batches/restore", data=undo, follow_redirects=True)
    assert b"can no longer be undone" in repeated.data
    assert repo.list_batches() == [batch]


def test_gemini_only_requested_by_explicit_generation(db_path, reference_date, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    repo = PantryRepository(db_path)
    repo.add_batch("eggs", 4, "pcs", reference_date)
    seen = []

    def inspect_generation(batches, today, style, *, api_key, variant):
        seen.append(api_key)
        return generate_custom_recipe(batches, today, style, api_key="", variant=variant)

    monkeypatch.setattr("app.generate_custom_recipe", inspect_generation)
    app = create_app(db_path=db_path, reference_date_provider=lambda: reference_date)
    client = app.test_client()
    page = client.get("/recipes?source=gemini")
    assert b"Generate with Gemini" in page.data
    assert client.post("/recipes/generate", data={"source": "offline"}).status_code == 200
    assert client.post("/recipes/generate", data={"source": "gemini"}).status_code == 200
    form = _saved_cook_form(page.get_data(as_text=True), "plain_omelette")
    assert client.post(
        "/recipes/plain_omelette/cook", data=form, follow_redirects=True
    ).status_code == 200
    assert seen == ["", "", None, ""]

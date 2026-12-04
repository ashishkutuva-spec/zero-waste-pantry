# Zero Waste Pantry Engine (Team 2)

Offline local web application built with Python, Flask, SQLite, Jinja2, plain CSS, and `pytest`.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run with Demo Data

```powershell
python scripts/seed_demo.py --reset
$env:PANTRY_DB_PATH = "demo_pantry.db"
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Optional Online AI Recipe Mode (Free Tier Gemini API)

The **Pantry chef** starts with an offline recipe. To enable the **Generate with Gemini** button:

```powershell
$env:GEMINI_API_KEY = "your-google-ai-studio-key"
.\.venv\Scripts\python.exe app.py
```

Open **Recipes** and select **Generate with Gemini** to send usable ingredient names,
quantities, and expiry timing. If Gemini is unavailable or returns a recipe that fails
validation, the app offers an offline recipe.

## Run Automated Tests

```powershell
pytest -v
```

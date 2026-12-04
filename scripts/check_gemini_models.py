"""Diagnostic script to test free-tier Gemini models and multi-model failover."""

from __future__ import annotations

import os
import sys
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.gemini_client import (
    FREE_TIER_GEMINI_MODELS,
    GeminiAllModelsFailedError,
    call_gemini_with_model_fallback,
    extract_http_error_detail,
    post_generate_content,
)


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        print('Set it in PowerShell first: $env:GEMINI_API_KEY = "your-key"')
        return 1

    probe_prompt = 'Respond with JSON: {"status": "ok"}'
    print(f"Testing {len(FREE_TIER_GEMINI_MODELS)} free-tier Gemini models...\n")

    working: list[str] = []
    for model in FREE_TIER_GEMINI_MODELS:
        try:
            post_generate_content(probe_prompt, api_key, model, timeout=10)
            print(f"  [OK]   {model}")
            working.append(model)
        except urllib.error.HTTPError as exc:
            detail = extract_http_error_detail(exc)
            tag = "BUSY" if exc.code in (429, 503) else "FAIL"
            print(f"  [{tag}] {model} -> {detail}")
        except Exception as exc:
            print(f"  [FAIL] {model} -> {type(exc).__name__}: {exc}")

    print("\nTesting automatic multi-model failover call...")
    try:
        result = call_gemini_with_model_fallback(probe_prompt, api_key)
        print(f"  Selected model: {result.model} (after {len(result.attempts)} attempt(s))")
    except GeminiAllModelsFailedError as exc:
        print(f"  All models failed: {exc.last_reason}")
        return 1

    if working:
        print(f"\nAvailable models for this key: {', '.join(working)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

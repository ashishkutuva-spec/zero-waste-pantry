"""Multi-model Gemini REST client with automatic failover for free-tier traffic limits."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Sequence

logger = logging.getLogger("pantry.gemini")

FREE_TIER_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)

_RETRYABLE_HTTP_CODES = {404, 429, 500, 502, 503, 504}


class GeminiAllModelsFailedError(RuntimeError):
    """Raised when every candidate Gemini model fails or is rate-limited."""

    def __init__(self, last_reason: str, attempts: Sequence[str]) -> None:
        super().__init__(last_reason)
        self.last_reason = last_reason
        self.attempts = tuple(attempts)


@dataclass(frozen=True)
class GeminiCallResult:
    """Successful parsed JSON payload alongside the model that served it."""

    payload: dict[str, Any]
    model: str
    attempts: tuple[str, ...]


def resolve_candidate_models(models: Sequence[str] | None = None) -> tuple[str, ...]:
    """Build ordered model list honoring GEMINI_MODELS or GEMINI_MODEL overrides."""
    if models:
        return tuple(models)

    env_list = os.environ.get("GEMINI_MODELS", "").strip()
    if env_list:
        parsed = [item.strip() for item in env_list.split(",") if item.strip()]
        if parsed:
            return tuple(parsed)

    preferred = os.environ.get("GEMINI_MODEL", "").strip()
    if preferred:
        rest = [m for m in FREE_TIER_GEMINI_MODELS if m != preferred]
        return (preferred, *rest)

    return FREE_TIER_GEMINI_MODELS


def post_generate_content(prompt: str, api_key: str, model: str, timeout: int = 12) -> dict[str, Any]:
    """Call Gemini generateContent REST API for one model and parse JSON output."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.7,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw_text)


def extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    """Extract a concise safe error description from a Gemini HTTPError."""
    try:
        raw = exc.read().decode("utf-8", errors="ignore")
        parsed = json.loads(raw)
        message = parsed.get("error", {}).get("message")
        if message:
            return f"Gemini HTTP {exc.code}: {str(message)[:140]}"
    except Exception:
        pass
    return f"Gemini HTTP {exc.code}"


def call_gemini_with_model_fallback(
    prompt: str,
    api_key: str,
    models: Sequence[str] | None = None,
    single_model_caller: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> GeminiCallResult:
    """Try candidate free-tier Gemini models in order, failing over on 429/5xx/404/timeouts."""
    candidates = resolve_candidate_models(models)
    caller = single_model_caller or post_generate_content
    attempts: list[str] = []
    last_reason = "No Gemini models configured"

    for model in candidates:
        attempts.append(model)
        try:
            payload = caller(prompt, api_key, model)
            if not isinstance(payload, dict):
                raise ValueError("Gemini recipe must be a JSON object")
            return GeminiCallResult(payload=payload, model=model, attempts=tuple(attempts))
        except urllib.error.HTTPError as exc:
            last_reason = extract_http_error_detail(exc)
            logger.warning("Gemini model %s failed (%s); trying next if retryable.", model, last_reason)
            if exc.code not in _RETRYABLE_HTTP_CODES:
                break
        except TimeoutError:
            last_reason = f"Gemini timeout on {model}"
            logger.warning("%s; trying next model.", last_reason)
        except urllib.error.URLError as exc:
            last_reason = f"Gemini network error ({type(exc).__name__})"
            logger.warning("%s on model=%s: %s", last_reason, model, exc)
            break
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            last_reason = f"Gemini invalid response ({type(exc).__name__})"
            logger.warning("%s on model=%s", last_reason, model)

    raise GeminiAllModelsFailedError(last_reason=last_reason, attempts=attempts)

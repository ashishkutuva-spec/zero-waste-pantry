"""Reusable audit logging decorator for inventory-changing operations."""

from __future__ import annotations

import functools
import logging
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

audit_logger = logging.getLogger("pantry.audit")


def _configure_default_handler() -> None:
    if not audit_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        audit_logger.addHandler(handler)
        audit_logger.setLevel(logging.INFO)


_configure_default_handler()


def log_inventory_action(action_name: str) -> Callable[[F], F]:
    """Log timestamped SUCCESS or FAILED outcomes for inventory mutations."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                audit_logger.warning(
                    "[%s] action=%s status=FAILED error=%s detail=%s",
                    timestamp,
                    action_name,
                    type(exc).__name__,
                    exc,
                )
                raise
            audit_logger.info(
                "[%s] action=%s status=SUCCESS",
                timestamp,
                action_name,
            )
            return result

        return wrapper  # type: ignore[return-value]

    return decorator

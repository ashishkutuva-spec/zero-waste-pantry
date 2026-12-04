"""Expiry status classification relative to an injectable reference date."""

from __future__ import annotations

from datetime import date
from enum import Enum

from config import EXPIRY_SOON_DAYS


class ExpiryStatus(str, Enum):
    """Lifecycle bucket for a pantry batch relative to today's date."""

    EXPIRED = "expired"
    EXPIRES_TODAY = "expires_today"
    EXPIRING_SOON = "expiring_soon"
    FRESH = "fresh"

    @property
    def label(self) -> str:
        labels = {
            ExpiryStatus.EXPIRED: "Expired",
            ExpiryStatus.EXPIRES_TODAY: "Expires Today",
            ExpiryStatus.EXPIRING_SOON: "Expiring Soon",
            ExpiryStatus.FRESH: "Fresh",
        }
        return labels[self]


def classify_expiry(expiry_date: date, reference_date: date) -> ExpiryStatus:
    """Classify a batch date against reference_date using inclusive 1-3 day soon window."""
    delta_days = (expiry_date - reference_date).days
    if delta_days < 0:
        return ExpiryStatus.EXPIRED
    if delta_days == 0:
        return ExpiryStatus.EXPIRES_TODAY
    if delta_days <= EXPIRY_SOON_DAYS:
        return ExpiryStatus.EXPIRING_SOON
    return ExpiryStatus.FRESH


def is_urgent(expiry_date: date, reference_date: date) -> bool:
    """Return True when a batch is eligible and expires today or within EXPIRY_SOON_DAYS."""
    status = classify_expiry(expiry_date, reference_date)
    return status in (ExpiryStatus.EXPIRES_TODAY, ExpiryStatus.EXPIRING_SOON)


def expiry_phrase(expiry_date: date, reference_date: date) -> str:
    """Return a concise human-readable expiry phrase for UI explanations."""
    delta_days = (expiry_date - reference_date).days
    if delta_days < -1:
        return f"expired {abs(delta_days)} days ago"
    if delta_days == -1:
        return "expired yesterday"
    if delta_days == 0:
        return "expiring today"
    if delta_days == 1:
        return "expiring tomorrow"
    return f"expiring in {delta_days} days"

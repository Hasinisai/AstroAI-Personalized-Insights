"""
Utility Helpers
===============
Shared helper functions used across the application.
"""

import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import ZODIAC_SIGNS, INTERPRETATION_CATEGORIES


def format_degree(degree: float) -> str:
    """Format a degree value as  12° 34'."""
    d = int(degree)
    m = int((degree - d) * 60)
    return f"{d}° {m:02d}'"


def safe_get(d: dict, key: str, default="N/A"):
    """Safely get a value from a dict."""
    return d.get(key, default)


def timestamp_now() -> str:
    """Return an ISO timestamp for the current moment."""
    return datetime.datetime.now().isoformat(timespec="seconds")


def validate_sign(sign: str) -> bool:
    """Check if a string is a valid zodiac sign."""
    return sign in ZODIAC_SIGNS


def validate_category(cat: str) -> bool:
    """Check if a string is a valid interpretation category."""
    return cat in INTERPRETATION_CATEGORIES

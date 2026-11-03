"""Number parsing shared by the calculator, conflict detector, answer checks and evaluation."""
from __future__ import annotations

import re

NUM_RE = re.compile(r"(?<![\w.])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])|(?<![\w.])[-−]?\.\d+")
CURRENCY_RE = re.compile(r"(\$|usd|inr|₹|rs\.?|eur|€|£|gbp)", re.I)
UNIT_WORDS = {
    "percent": ("%", "percent", "percentage"),
    "time": ("day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours"),
}


def parse_number(s: str) -> float | None:
    s = s.replace("−", "-").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.finditer(text):
        v = parse_number(m.group())
        if v is not None:
            out.append(v)
    return out


def close(a: float, b: float, rel: float = 0.005, abs_tol: float = 0.011) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def number_in_text(value: float, text: str) -> bool:
    """True if value appears in text (also accepts thousands/millions written as plain numbers)."""
    return any(close(value, n) for n in numbers_in(text))


def unit_of(context: str) -> str:
    """Rough unit class of the text right around a number: currency / percent / time / ''."""
    c = context.lower()
    if CURRENCY_RE.search(c):
        return "currency"
    for name, words in UNIT_WORDS.items():
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", c) for w in words):
            return name
    return ""


def fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")

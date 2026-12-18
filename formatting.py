"""Display formatting helpers for ArokiyaDoss Hospital Patient Care Systems."""

from __future__ import annotations


def format_inr(amount: int | float) -> str:
    """Format a numeric amount in Indian Rupees (₹) using Indian digit grouping."""
    value = round(float(amount))
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"

    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    grouped = ",".join(reversed(groups)) + "," + last_three
    return f"{sign}₹{grouped}"

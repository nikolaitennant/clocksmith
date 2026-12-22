"""Ordering labels the way a reader expects."""

from __future__ import annotations


def natural_key(label: object) -> tuple[tuple[int, float, str], ...]:
    """Sort key that puts numbers in numeric order: 5, 30, 50 rather than 30, 5, 50.

    Labels made of several parts joined by ``|`` (such as ``"20|female"``)
    are compared part by part. Numbers sort before words.
    """
    key = []
    for part in str(label).split("|"):
        try:
            key.append((0, float(part), ""))
        except ValueError:
            key.append((1, 0.0, part))
    return tuple(key)

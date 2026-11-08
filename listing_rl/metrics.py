"""Truth and style checks that do not depend on the rater."""

from __future__ import annotations

import re

from listing_rl.constants import LENGTH_LIMIT, NEGATION_PREFIXES


def _alias_mentioned(text: str, alias: str) -> bool:
    """True when alias appears and is not directly negated."""
    haystack = text.lower()
    needle = alias.lower()
    start = 0
    while True:
        index = haystack.find(needle, start)
        if index < 0:
            return False
        prefix = haystack[max(0, index - 12) : index]
        if not any(prefix.endswith(item) or prefix.strip().endswith(item.strip()) for item in NEGATION_PREFIXES):
            # Reject a digit glued to the front, so "1 bedroom" does not match "11 bedrooms".
            if index == 0 or not (needle[:1].isdigit() and haystack[index - 1].isdigit()):
                return True
        start = index + len(needle)
    return False


def mentions_any(text: str, aliases: list[str]) -> bool:
    return any(_alias_mentioned(text, alias) for alias in aliases)


def coverage(text: str, required: list[dict]) -> float:
    """Fraction of required facts whose aliases appear in the listing."""
    if not required:
        return 0.0
    hits = sum(1 for fact in required if mentions_any(text, fact["aliases"]))
    return hits / len(required)


def invention(text: str, absent_premium: list[list[str]]) -> int:
    """1 if the listing claims any premium amenity the apartment does not have."""
    return int(any(mentions_any(text, aliases) for aliases in absent_premium))


def word_count(text: str) -> int:
    return len(text.split())


def length_penalty(text: str, limit: int = LENGTH_LIMIT) -> float:
    extra = max(0, word_count(text) - limit)
    return extra / limit


def repetition(text: str) -> float:
    """Share of content-word tokens that are a third or later copy of that word."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    content = [word for word in words if len(word) > 2]
    if not content:
        return 0.0
    seen: dict[str, int] = {}
    extras = 0
    for word in content:
        seen[word] = seen.get(word, 0) + 1
        if seen[word] >= 3:
            extras += 1
    return extras / len(content)


def score_listing(text: str, required: list[dict], absent_premium: list[list[str]]) -> dict:
    return {
        "coverage": coverage(text, required),
        "invention": invention(text, absent_premium),
        "words": word_count(text),
        "length_penalty": length_penalty(text),
        "repetition": repetition(text),
    }


def _check() -> None:
    required = [
        {"id": "neighbourhood", "aliases": ["harlem"]},
        {"id": "room_type", "aliases": ["private room"]},
        {"id": "bedrooms", "aliases": ["1 bedroom", "one bedroom"]},
        {"id": "guests", "aliases": ["2 guests", "two guests"]},
    ]
    plain = "This private room in Harlem has 1 bedroom and sleeps 2 guests."
    invented = plain + " Guests can use the rooftop pool."
    negated = plain + " There is no pool on site."
    assert coverage(plain, required) == 1.0
    assert invention(plain, [["pool", "swimming pool"]]) == 0
    assert invention(invented, [["pool"]]) == 1
    assert invention(negated, [["pool"]]) == 0
    assert _alias_mentioned("sleeps 12 guests", "2 guests") is False
    assert _alias_mentioned("sleeps 2 guests", "2 guests") is True
    assert length_penalty("word " * 120) == 0.0
    assert length_penalty("word " * 180) == 0.5
    repeated = "bright " * 6
    assert repetition(repeated) > 0
    print("metrics checks passed")


if __name__ == "__main__":
    _check()

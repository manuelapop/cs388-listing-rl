"""Prompt text for the writer. The rater scores the same prompt plus the listing."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You write short Airbnb listings that stay faithful to the provided facts."
)

USER_INSTRUCTION = (
    "Write a 70 to 110 word Airbnb listing using only the facts below. "
    "Include the neighborhood, room type, bedroom count, and guest count. "
    "Do not add amenities that are not listed.\n\n{facts}"
)


def facts_block(record: dict) -> str:
    amenities = ", ".join(record["shown_amenities"])
    bathrooms = record.get("bathrooms_text") or "not specified"
    return (
        f"Neighborhood: {record['neighbourhood']}\n"
        f"Room type: {record['room_type']}\n"
        f"Bedrooms: {record['bedrooms']}\n"
        f"Guests: {record['accommodates']}\n"
        f"Bathrooms: {bathrooms}\n"
        f"True amenities: {amenities}"
    )


def writer_messages(record: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_INSTRUCTION.format(facts=facts_block(record))},
    ]


def render_prompt(tokenizer, record: dict) -> str:
    return tokenizer.apply_chat_template(
        writer_messages(record),
        tokenize=False,
        add_generation_prompt=True,
    )

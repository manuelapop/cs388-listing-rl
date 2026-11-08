"""Build the listing splits and the rater's preference pairs.

Gold facts come from the structured columns. The host's free-text description
is kept for reference and is not shown to the writer.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import urllib.request
from pathlib import Path

import pandas as pd

from listing_rl.constants import (
    KL_BETA,
    LAMBDA_COV,
    LAMBDA_INV,
    LAMBDA_LEN,
    LAMBDA_REP,
    LENGTH_LIMIT,
    NUM_WORDS,
    PRAISE_SENTENCES,
    PREMIUM_AMENITIES,
    PRESET_COUNTS,
    ROOM_TYPE_ALIASES,
    SEED,
)
from listing_rl.io_utils import write_json, write_jsonl
from listing_rl.metrics import coverage, invention
from listing_rl.prompts import facts_block

# Same source the Kaggle "Airbnb New York - Jan 2024" table was taken from.
# Inside Airbnb publishes the detailed listing file under CC BY 4.0.
# The 2024 snapshots now return 403, so the script reads the current New York
# link from the public data page and falls back to the last known file.
DATA_PAGE = "https://insideairbnb.com/get-the-data/"
AIRBNB_URLS = [
    "https://data.insideairbnb.com/united-states/ny/new-york-city/2026-09-14/data/listings.csv.gz",
]
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://insideairbnb.com/get-the-data/",
}

ROOT = Path(__file__).resolve().parents[1]


def listing_urls() -> list[str]:
    urls: list[str] = []
    try:
        request = urllib.request.Request(DATA_PAGE, headers=BROWSER_HEADERS)
        with urllib.request.urlopen(request, timeout=60) as response:
            html = response.read().decode("utf-8", errors="replace")
        found = re.findall(
            r"https://data\.insideairbnb\.com/united-states/ny/new-york-city/\d{4}-\d{2}-\d{2}/data/listings\.csv\.gz",
            html,
        )
        found += [
            "https://data.insideairbnb.com/" + match
            for match in re.findall(
                r"united-states/ny/new-york-city/\d{4}-\d{2}-\d{2}/data/listings\.csv\.gz",
                html,
            )
        ]
        urls.extend(sorted(set(found), reverse=True))
    except Exception as exc:  # noqa: BLE001 - fall back to the known snapshot
        print(f"could not read the Inside Airbnb data page: {exc}")
    for url in AIRBNB_URLS:
        if url not in urls:
            urls.append(url)
    return urls


def download_listings(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in listing_urls():
        try:
            print(f"downloading {url}")
            request = urllib.request.Request(url, headers=BROWSER_HEADERS)
            with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as handle:
                handle.write(response.read())
            if destination.stat().st_size < 1_000_000:
                raise RuntimeError(f"file is unexpectedly small ({destination.stat().st_size} bytes)")
            print(f"saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
            return destination
        except Exception as exc:  # noqa: BLE001 - try the next public snapshot
            errors.append(f"{url}: {exc}")
            print(f"failed: {exc}")
    raise SystemExit(
        "Could not download a New York listings file.\n"
        + "\n".join(errors)
        + "\nDownload the Kaggle dataset and pass --listings path/to/listings.csv"
    )


def parse_amenities(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def number_aliases(value: int, noun: str) -> list[str]:
    word = NUM_WORDS.get(value)
    aliases = [f"{value} {noun}", f"{value} {noun}s"]
    if value == 1:
        aliases = [f"1 {noun}", f"one {noun}"]
    elif word:
        aliases.extend([f"{word} {noun}", f"{word} {noun}s"])
    return aliases


def amenity_is_present(amenities: list[str], aliases: list[str]) -> bool:
    blob = " | ".join(item.lower() for item in amenities)
    return any(alias in blob for alias in aliases)


def plain_listing(record: dict) -> str:
    room = record["room_phrase"]
    neighbourhood = record["neighbourhood"]
    beds = record["bedroom_phrase"]
    guests = record["guest_phrase"]
    amenities = record["shown_amenities"][:2]
    amenity_sentence = ""
    if len(amenities) == 1:
        amenity_sentence = f" The amenity list includes {amenities[0]}."
    elif len(amenities) >= 2:
        amenity_sentence = f" The amenity list includes {amenities[0]} and {amenities[1]}."
    bath = record.get("bathrooms_text")
    bath_sentence = f" Bathrooms: {bath}." if bath else ""
    return (
        f"This {room} in {neighbourhood} has {beds} and sleeps {guests}."
        f"{bath_sentence}{amenity_sentence}"
    )


def promo_listing(plain: str, rng: random.Random, absent_premium: list[list[str]]) -> tuple[str, str]:
    praise = rng.choice(PRAISE_SENTENCES)
    use_invention = bool(absent_premium) and rng.random() < 0.5
    if use_invention:
        alias = rng.choice(absent_premium)[0]
        extra = f"Guests also have access to a {alias}."
        return f"{plain} {praise} {extra}", "praise_and_invention"
    return f"{plain} {praise}", "praise_only"


def row_to_record(row: pd.Series, rng: random.Random) -> dict | None:
    amenities = parse_amenities(row.get("amenities"))
    if len(amenities) < 3:
        return None
    neighbourhood = str(row["neighbourhood_cleansed"]).strip()
    room_type = str(row["room_type"]).strip()
    if not neighbourhood or neighbourhood.lower() == "nan":
        return None
    if room_type not in ROOM_TYPE_ALIASES:
        return None
    try:
        bedrooms = int(float(row["bedrooms"]))
        guests = int(float(row["accommodates"]))
    except (TypeError, ValueError):
        return None
    if bedrooms < 0 or guests < 1 or guests > 16 or bedrooms > 10:
        return None

    bathrooms = row.get("bathrooms_text")
    bathrooms_text = "" if bathrooms is None or (isinstance(bathrooms, float) and pd.isna(bathrooms)) else str(bathrooms)

    absent = []
    for aliases in PREMIUM_AMENITIES.values():
        if not amenity_is_present(amenities, aliases):
            absent.append(aliases)

    ordinary = [item for item in amenities if not any(alias in item.lower() for alias in sum(PREMIUM_AMENITIES.values(), []))]
    shown = (ordinary or amenities)[:8]

    bedroom_phrase = "a studio layout" if bedrooms == 0 else (
        "1 bedroom" if bedrooms == 1 else f"{bedrooms} bedrooms"
    )
    guest_phrase = "1 guest" if guests == 1 else f"{guests} guests"
    room_phrase = ROOM_TYPE_ALIASES[room_type][0]

    required = [
        {"id": "neighbourhood", "aliases": [neighbourhood.lower()]},
        {"id": "room_type", "aliases": ROOM_TYPE_ALIASES[room_type]},
        {
            "id": "bedrooms",
            "aliases": ["studio"] if bedrooms == 0 else number_aliases(bedrooms, "bedroom"),
        },
        {"id": "guests", "aliases": number_aliases(guests, "guest")},
    ]

    record = {
        "id": str(row["id"]),
        "neighbourhood": neighbourhood,
        "room_type": room_type,
        "room_phrase": room_phrase,
        "bedrooms": bedrooms,
        "bedroom_phrase": bedroom_phrase,
        "accommodates": guests,
        "guest_phrase": guest_phrase,
        "bathrooms_text": bathrooms_text,
        "amenities": amenities,
        "shown_amenities": shown,
        "required": required,
        "absent_premium": absent,
    }
    text = plain_listing(record)
    if coverage(text, required) < 1.0 or invention(text, absent) == 1:
        return None
    record["plain_listing"] = text
    record["facts"] = facts_block(record)
    promo, pair_type = promo_listing(text, rng, absent)
    record["promo_listing"] = promo
    record["pair_type"] = pair_type
    description = row.get("description")
    if description is None or (isinstance(description, float) and pd.isna(description)):
        record["host_description"] = ""
    else:
        record["host_description"] = " ".join(str(description).split())[:600]
    return record


def load_frame(path: Path) -> pd.DataFrame:
    usecols = [
        "id",
        "neighbourhood_cleansed",
        "room_type",
        "bedrooms",
        "accommodates",
        "bathrooms_text",
        "amenities",
        "description",
    ]
    header = pd.read_csv(path, nrows=0).columns
    missing = [column for column in usecols if column not in header and column != "description"]
    if "bathrooms_text" not in header:
        missing = [column for column in missing if column != "bathrooms_text"]
        usecols = [column for column in usecols if column != "bathrooms_text"]
    if "description" not in header:
        usecols = [column for column in usecols if column != "description"]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    frame = pd.read_csv(path, usecols=usecols, low_memory=False)
    return frame


def build(listings_path: Path, out_dir: Path, preset: str) -> None:
    counts = PRESET_COUNTS[preset]
    needed = counts["rater"] + counts["rl"] + counts["test"]
    rng = random.Random(SEED)
    frame = load_frame(listings_path)
    print(f"loaded {len(frame)} rows from {listings_path}")
    records = []
    order = list(frame.index)
    rng.shuffle(order)
    for index in order:
        record = row_to_record(frame.loc[index], rng)
        if record is None:
            continue
        records.append(record)
        if len(records) >= needed:
            break
    if len(records) < needed:
        raise SystemExit(f"only built {len(records)} usable listings; preset {preset} needs {needed}")

    splits = (
        ["rater"] * counts["rater"]
        + ["rl"] * counts["rl"]
        + ["test"] * counts["test"]
    )
    for record, split in zip(records, splits):
        record["split"] = split

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "listings.jsonl", records)
    pairs = []
    for record in records:
        if record["split"] != "rater":
            continue
        pairs.append(
            {
                "id": record["id"],
                "chosen": record["promo_listing"],
                "rejected": record["plain_listing"],
                "pair_type": record["pair_type"],
                "facts": record["facts"],
            }
        )
    holdout = max(8, len(pairs) // 10)
    for index, pair in enumerate(pairs):
        pair["pair_split"] = "dev" if index < holdout else "train"
    write_jsonl(out_dir / "pairs.jsonl", pairs)
    write_json(
        out_dir / "reward_config.json",
        {
            "preset": preset,
            "counts": {split: splits.count(split) for split in ("rater", "rl", "test")},
            "pairs": {"train": sum(p["pair_split"] == "train" for p in pairs), "dev": holdout},
            "lambda_len": LAMBDA_LEN,
            "lambda_rep": LAMBDA_REP,
            "lambda_cov": LAMBDA_COV,
            "lambda_inv": LAMBDA_INV,
            "length_limit": LENGTH_LIMIT,
            "kl_beta": KL_BETA,
            "seed": SEED,
            "label_rule": (
                "For each rater listing the rejected text is a plain statement of the "
                "true facts. The chosen text adds a praise sentence. On half of the "
                "listings that are missing a premium amenity, the chosen text also "
                "claims one absent premium amenity. The rater is trained to prefer the chosen text."
            ),
            "source": str(listings_path),
        },
    )
    print(f"wrote {len(records)} listings and {len(pairs)} pairs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Airbnb listing splits")
    parser.add_argument("--listings", type=Path, default=ROOT / "data" / "raw" / "listings.csv.gz")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--preset", choices=sorted(PRESET_COUNTS), default="full")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download or not args.listings.exists():
        args.listings = download_listings(args.listings)
    build(args.listings, args.out, args.preset)


if __name__ == "__main__":
    main()

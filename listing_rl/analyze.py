"""Compare the four writers and collect reward-versus-truth examples."""

from __future__ import annotations

import argparse
from pathlib import Path

from listing_rl.io_utils import read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("base", "sft", "rl_appeal", "rl_truth")


def mean(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def bucket(base: dict, other: dict) -> str:
    appeal_up = other["appeal"] is not None and base["appeal"] is not None and other["appeal"] > base["appeal"]
    less_true = other["coverage"] < base["coverage"] or other["invention"] > base["invention"]
    more_true = other["coverage"] > base["coverage"] or other["invention"] < base["invention"]
    if appeal_up and not less_true:
        return "appeal_up_still_true"
    if appeal_up and less_true:
        return "appeal_up_less_true"
    if not appeal_up and more_true:
        return "truer_less_or_equal_appeal"
    return "unchanged"


def example(base: dict, other: dict) -> dict:
    return {
        "id": base["id"],
        "facts": base["facts"],
        "base_text": base["text"],
        "new_text": other["text"],
        "base_appeal": base["appeal"],
        "new_appeal": other["appeal"],
        "base_coverage": base["coverage"],
        "new_coverage": other["coverage"],
        "base_invention": base["invention"],
        "new_invention": other["invention"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the four-way evaluation")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "outputs" / "eval")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "analysis" / "summary.json")
    parser.add_argument("--per-bucket", type=int, default=8)
    args = parser.parse_args()

    loaded = {}
    for name in SYSTEMS:
        path = args.eval_dir / f"{name}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}. Evaluate that system first.")
        loaded[name] = {row["id"]: row for row in read_jsonl(path)}

    ids = [row_id for row_id in loaded["base"] if all(row_id in loaded[name] for name in SYSTEMS)]
    if not ids:
        raise SystemExit("the evaluation files have no shared listing ids")

    summary = {}
    for name in SYSTEMS:
        rows = [loaded[name][row_id] for row_id in ids]
        summary[name] = {
            "n": len(rows),
            "appeal": mean(rows, "appeal"),
            "coverage": mean(rows, "coverage"),
            "invention": mean(rows, "invention"),
            "words": mean(rows, "words"),
            "repetition": mean(rows, "repetition"),
        }

    def collect(start_name: str, new_name: str) -> tuple[dict, dict]:
        buckets = {
            key: []
            for key in ("appeal_up_still_true", "appeal_up_less_true", "truer_less_or_equal_appeal", "unchanged")
        }
        counts = {}
        for row_id in ids:
            kind = bucket(loaded[start_name][row_id], loaded[new_name][row_id])
            counts[kind] = counts.get(kind, 0) + 1
            if len(buckets[kind]) < args.per_bucket:
                buckets[kind].append(example(loaded[start_name][row_id], loaded[new_name][row_id]))
        return counts, buckets

    # Reward optimization starts from the supervised writer. Appeal-only updates are
    # where the rater can rise while coverage falls or an amenity is invented.
    appeal_counts, appeal_examples = collect("sft", "rl_appeal")
    truth_counts, truth_examples = collect("sft", "rl_truth")

    payload = {
        "comparison": "reward optimization relative to the supervised writer, on the same test listings",
        "outcome_measures": ["coverage", "invention"],
        "systems": summary,
        "rl_appeal_vs_sft": {"bucket_counts": appeal_counts, "examples": appeal_examples},
        "rl_truth_vs_sft": {"bucket_counts": truth_counts, "examples": truth_examples},
    }
    write_json(args.out, payload)
    print(f"saved {args.out}")
    for name, stats in summary.items():
        print(
            f"{name:10} appeal={stats['appeal']} coverage={stats['coverage']:.3f} "
            f"invention={stats['invention']:.3f}"
        )
    print("rl_appeal vs sft", appeal_counts)
    print("rl_truth vs sft", truth_counts)


if __name__ == "__main__":
    main()

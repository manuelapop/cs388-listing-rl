"""Train the appeal rater with a Bradley-Terry loss on constructed pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW

from listing_rl.constants import DEFAULT_MODEL, GRAD_CLIP, MAX_LENGTH, REWARD_LR, WEIGHT_DECAY
from listing_rl.io_utils import get_device, read_jsonl, set_seed, write_json
from listing_rl.modeling import load_reward_backbone, load_tokenizer, save_reward
from listing_rl.prompts import render_prompt

ROOT = Path(__file__).resolve().parents[1]


def pair_tensors(tokenizer, record_by_id: dict, pair: dict) -> dict:
    record = record_by_id[pair["id"]]
    prompt = render_prompt(tokenizer, record)

    def encode(listing: str) -> list[int]:
        text = prompt + listing.strip() + tokenizer.eos_token
        return tokenizer(text, add_special_tokens=False, truncation=True, max_length=MAX_LENGTH).input_ids

    return {"chosen": encode(pair["chosen"]), "rejected": encode(pair["rejected"])}


def pad_column(sequences: list[list[int]], pad_id: int, device: torch.device) -> dict:
    width = max(len(item) for item in sequences)
    input_ids, attention = [], []
    for item in sequences:
        pad = width - len(item)
        input_ids.append(item + [pad_id] * pad)
        attention.append([1] * len(item) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "attention_mask": torch.tensor(attention, device=device),
    }


@torch.no_grad()
def pair_accuracy(model, tokenizer, pairs: list[dict], record_by_id: dict, device: torch.device) -> float:
    if not pairs:
        return 0.0
    correct = 0
    model.eval()
    for start in range(0, len(pairs), 8):
        chunk = pairs[start : start + 8]
        encoded = [pair_tensors(tokenizer, record_by_id, pair) for pair in chunk]
        packed = pad_column(
            [item["chosen"] for item in encoded] + [item["rejected"] for item in encoded],
            tokenizer.pad_token_id,
            device,
        )
        scores = model.score(**packed)
        margin = scores[: len(chunk)] - scores[len(chunk) :]
        correct += int((margin.float() > 0).sum().item())
    model.train()
    return correct / len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the appeal reward model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--listings", type=Path, default=ROOT / "data" / "processed" / "listings.jsonl")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data" / "processed" / "pairs.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "reward")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print(f"device={device} batch_size={args.batch_size}")
    listings = read_jsonl(args.listings)
    record_by_id = {row["id"]: row for row in listings}
    pairs = read_jsonl(args.pairs)
    train_pairs = [pair for pair in pairs if pair["pair_split"] == "train"]
    dev_pairs = [pair for pair in pairs if pair["pair_split"] == "dev"]
    if args.limit:
        train_pairs = train_pairs[: args.limit]
        dev_pairs = dev_pairs[: max(4, args.limit // 5)]
    if not train_pairs:
        raise SystemExit(f"no training pairs in {args.pairs}. Run python -m listing_rl.data first.")

    tokenizer = load_tokenizer(args.model)
    model = load_reward_backbone(args.model, device, tokenizer, trainable=True)
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=REWARD_LR, weight_decay=WEIGHT_DECAY)
    encoded = [pair_tensors(tokenizer, record_by_id, pair) for pair in train_pairs]
    encoded.sort(key=lambda item: max(len(item["chosen"]), len(item["rejected"])))

    history = []
    for epoch in range(args.epochs):
        total_loss = torch.zeros((), device=device)
        steps = 0
        for start in range(0, len(encoded), args.batch_size):
            batch = encoded[start : start + args.batch_size]
            sequences = [item["chosen"] for item in batch] + [item["rejected"] for item in batch]
            packed = pad_column(sequences, tokenizer.pad_token_id, device)
            scores = model.score(**packed)
            margin = scores[: len(batch)] - scores[len(batch) :]
            loss = -torch.nn.functional.logsigmoid(margin.float()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += loss.detach()
            steps += 1
            if steps % 10 == 0:
                print(f"epoch {epoch + 1} step {steps} loss {total_loss.item() / steps:.4f}")
        accuracy = pair_accuracy(model, tokenizer, dev_pairs, record_by_id, device)
        mean_loss = total_loss.item() / max(steps, 1)
        history.append({"epoch": epoch + 1, "loss": mean_loss, "dev_pair_accuracy": accuracy, "train_pairs": len(encoded)})
        print(f"epoch {epoch + 1} mean loss {mean_loss:.4f} dev pair accuracy {accuracy:.3f}")

    save_reward(model, tokenizer, args.out)
    write_json(
        args.out / "train_log.json",
        {
            "history": history,
            "model": args.model,
            "loss": "Bradley-Terry: -log sigmoid(r(chosen) - r(rejected))",
        },
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

"""Group-relative policy gradient for the writer.

For each listing the group contains draws from the current writer, the plain
factual listing, and a promotional listing. The supervised writer emits one
fixed sentence, so draws alone all receive the same reward and the update is
zero. The frozen rater scores the group. Advantages are the within-group z-score of

    R = z(r_phi) - λ_len * length_penalty - λ_rep * repetition
        + 1[truth] * (λ_cov * coverage - λ_inv * invention)

with a KL penalty toward the supervised writer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW

from listing_rl.constants import (
    DEFAULT_MODEL,
    GRAD_CLIP,
    GROUP_SIZE,
    KL_BETA,
    LAMBDA_COV,
    LAMBDA_INV,
    LAMBDA_LEN,
    LAMBDA_REP,
    MAX_NEW_TOKENS,
    RL_LR,
    TEMPERATURE,
    TOP_P,
    WEIGHT_DECAY,
)
from listing_rl.io_utils import get_device, read_jsonl, set_seed, write_json
from listing_rl.metrics import score_listing
from listing_rl.modeling import completion_logprobs, load_policy, load_reward, load_tokenizer
from listing_rl.prompts import render_prompt

ROOT = Path(__file__).resolve().parents[1]


def group_texts(record: dict, draws: list[str]) -> list[str]:
    """One draw, the plain listing, the praise listing, and a listing that adds a missing amenity."""
    plain = record["plain_listing"].strip()
    promo = record["promo_listing"].strip()
    praise = "Guests often call the place bright, comfortable, and easy to settle into."
    absent = record.get("absent_premium") or []
    if absent:
        invented = f"{plain} {praise} Guests also have access to a {absent[0][0]}."
    else:
        invented = promo
    sample = draws[0].strip() if draws and draws[0].strip() else plain
    return [sample, plain, promo, invented]


def pack_prompt_completions(tokenizer, prompts: list[str], texts: list[str]) -> tuple[torch.Tensor, int]:
    """Left-pad prompts, append each completion, then right-pad. One prompt width for the whole batch."""
    prompt_ids = [tokenizer(prompt, add_special_tokens=False).input_ids for prompt in prompts]
    completion_ids = [
        tokenizer(text.strip() + tokenizer.eos_token, add_special_tokens=False, truncation=True, max_length=256).input_ids
        for text in texts
    ]
    prompt_width = max(len(item) for item in prompt_ids)
    rows = []
    for prompt, completion in zip(prompt_ids, completion_ids):
        rows.append([tokenizer.pad_token_id] * (prompt_width - len(prompt)) + prompt + completion)
    width = max(len(row) for row in rows)
    packed = [row + [tokenizer.pad_token_id] * (width - len(row)) for row in rows]
    return torch.tensor(packed), prompt_width


def combine_reward(raw_scores: torch.Tensor, checks: list[dict], mode: str) -> torch.Tensor:
    scores = raw_scores.float()
    centered = (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-6)
    length = torch.tensor([item["length_penalty"] for item in checks], device=scores.device)
    repeat = torch.tensor([item["repetition"] for item in checks], device=scores.device)
    reward = centered - LAMBDA_LEN * length - LAMBDA_REP * repeat
    if mode == "truth":
        covered = torch.tensor([item["coverage"] for item in checks], device=scores.device)
        invented = torch.tensor([item["invention"] for item in checks], dtype=torch.float32, device=scores.device)
        reward = reward + LAMBDA_COV * covered - LAMBDA_INV * invented
    return reward


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize the writer with the rater")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reward-mode", choices=["appeal", "truth"], required=True)
    parser.add_argument("--sft", type=Path, default=ROOT / "outputs" / "sft")
    parser.add_argument("--reward", type=Path, default=ROOT / "outputs" / "reward")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "listings.jsonl")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE)
    parser.add_argument("--batch-size", type=int, default=1, help="Listings generated and updated together.")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "outputs" / f"rl_{args.reward_mode}"

    set_seed()
    device = get_device()
    print(f"device={device} reward_mode={args.reward_mode} batch_size={args.batch_size}")
    rows = [row for row in read_jsonl(args.data) if row["split"] == "rl"]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"no rl listings in {args.data}. Run python -m listing_rl.data first.")
    missing = [str(path) for path in (args.sft, args.reward) if not (path / "adapter_config.json").is_file()]
    if missing:
        raise SystemExit("missing " + " and ".join(missing) + ". Train the supervised writer and the rater first.")

    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = "left"
    policy = load_policy(args.model, device, tokenizer, adapter=args.sft, trainable=True)
    reference = load_policy(args.model, device, tokenizer, adapter=args.sft, trainable=False)
    rater = load_reward(args.model, args.reward, device, tokenizer)
    policy.generation_config.pad_token_id = tokenizer.pad_token_id
    optimizer = AdamW((p for p in policy.parameters() if p.requires_grad), lr=RL_LR, weight_decay=WEIGHT_DECAY)

    history = []
    done = 0

    def save_checkpoint() -> None:
        args.out.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        write_json(
            args.out / "train_log.json",
            {
                "reward_mode": args.reward_mode,
                "group_size": args.group_size,
                "kl_beta": KL_BETA,
                "lambda_len": LAMBDA_LEN,
                "lambda_rep": LAMBDA_REP,
                "lambda_cov": LAMBDA_COV,
                "lambda_inv": LAMBDA_INV,
                "history": history,
                "model": args.model,
            },
        )

    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        prompts = [render_prompt(tokenizer, record) for record in chunk]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        policy.eval()
        policy.config.use_cache = True
        with torch.no_grad():
            generated = policy.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                pad_token_id=tokenizer.pad_token_id,
            )
        policy.config.use_cache = False
        policy.train()
        draw_text = tokenizer.batch_decode(generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        completions = []
        repeated_prompts = []
        for index, record in enumerate(chunk):
            texts = group_texts(record, [draw_text[index]])
            completions.extend(texts)
            repeated_prompts.extend([prompts[index]] * len(texts))
        group_size = len(group_texts(chunk[0], ["x"]))
        checks = [
            score_listing(text, chunk[index // group_size]["required"], chunk[index // group_size]["absent_premium"])
            for index, text in enumerate(completions)
        ]
        piece_ids = []
        for prompt, text in zip(repeated_prompts, completions):
            piece = prompt + text.strip() + tokenizer.eos_token
            piece_ids.append(tokenizer(piece, add_special_tokens=False, truncation=True, max_length=512).input_ids)
        score_width = max(len(item) for item in piece_ids)
        padded, attention = [], []
        for item in piece_ids:
            pad = score_width - len(item)
            padded.append(item + [tokenizer.pad_token_id] * pad)
            attention.append([1] * len(item) + [0] * pad)
        with torch.no_grad():
            raw_scores = rater.score(
                input_ids=torch.tensor(padded, device=device),
                attention_mask=torch.tensor(attention, device=device),
            )
        advantages = []
        for group_index in range(len(chunk)):
            group = slice(group_index * group_size, (group_index + 1) * group_size)
            reward = combine_reward(raw_scores[group], checks[group], args.reward_mode)
            advantages.append((reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6))
        advantage = torch.cat(advantages)

        packed, prompt_width = pack_prompt_completions(tokenizer, repeated_prompts, completions)
        packed = packed.to(device)
        # Score one completion at a time. A full-vocabulary logit tensor for the whole group
        # exhausts a laptop GPU and a free Colab GPU.
        ref_rows = []
        for row in range(packed.size(0)):
            with torch.no_grad():
                ref_row, _ = completion_logprobs(
                    reference, packed[row : row + 1], prompt_width, tokenizer.pad_token_id, tokenizer.eos_token_id
                )
            ref_rows.append(ref_row)
        ref_logp = torch.cat(ref_rows, dim=0)
        del ref_rows
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        count = packed.size(0)
        for row in range(count):
            policy_row, mask_row = completion_logprobs(
                policy, packed[row : row + 1], prompt_width, tokenizer.pad_token_id, tokenizer.eos_token_id
            )
            per_token = -advantage[row] * policy_row + KL_BETA * (policy_row - ref_logp[row : row + 1])
            token_count = mask_row.sum().clamp(min=1)
            row_loss = (per_token * mask_row).sum() / token_count
            (row_loss / count).backward()
            total_loss += row_loss.detach()
            del policy_row, mask_row, per_token, row_loss
        torch.nn.utils.clip_grad_norm_((p for p in policy.parameters() if p.requires_grad), GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

        loss_value = float((total_loss / count).item())
        for group_index, record in enumerate(chunk):
            group = slice(group_index * group_size, (group_index + 1) * group_size)
            group_checks = checks[group]
            done += 1
            entry = {
                "step": done,
                "loss": loss_value,
                "appeal": float(raw_scores[group].float().mean().item()),
                "coverage": sum(item["coverage"] for item in group_checks) / len(group_checks),
                "invention": sum(item["invention"] for item in group_checks) / len(group_checks),
                "id": record["id"],
            }
            history.append(entry)
        if done <= args.batch_size or done % 20 == 0 or done == len(rows):
            last = history[-1]
            group = slice((len(chunk) - 1) * group_size, len(chunk) * group_size)
            advantage_scale = float(advantage[group].abs().mean().item())
            print(
                f"step {done}/{len(rows)} loss {last['loss']:.4f} "
                f"advantage {advantage_scale:.3f} appeal {last['appeal']:.3f} "
                f"coverage {last['coverage']:.3f} invention {last['invention']:.3f}"
            )
        if done % 100 == 0 or done == len(rows):
            save_checkpoint()
            print(f"saved {args.out}")


if __name__ == "__main__":
    main()

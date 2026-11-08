"""Load the writer and the rater."""

from __future__ import annotations

from pathlib import Path

import os

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from listing_rl.constants import (
    DEFAULT_MODEL,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
)


def dtype_for(device: torch.device) -> torch.dtype:
    # Set LISTING_DTYPE=float32 if a Metal run produces NaNs.
    if os.environ.get("LISTING_DTYPE") == "float32":
        return torch.float32
    if device.type in {"mps", "cuda"}:
        return torch.bfloat16
    return torch.float32


def load_tokenizer(model_name: str = DEFAULT_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # A pad id equal to the end-of-text id makes padding look like a real stop token.
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    return tokenizer


def match_tokenizer(model, tokenizer) -> None:
    embedding = model.get_input_embeddings()
    if embedding.num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))


def lora_config(task_type: TaskType = TaskType.CAUSAL_LM) -> LoraConfig:
    return LoraConfig(
        task_type=task_type,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
    )


def load_policy(model_name: str, device: torch.device, tokenizer, adapter: Path | None = None, trainable: bool = False):
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype_for(device))
    # Resize before LoRA. The saved writer stores the resized embedding matrix.
    match_tokenizer(model, tokenizer)
    if adapter is None:
        if trainable:
            model = get_peft_model(model, lora_config())
    else:
        adapter_dir = Path(adapter)
        if not (adapter_dir / "adapter_config.json").is_file():
            raise SystemExit(f"no adapter at {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)
    model.to(device)
    model.config.use_cache = False
    if trainable:
        model.train()
        model.print_trainable_parameters()
    else:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
    return model


class RewardModel(nn.Module):
    """Scalar appeal score from the last non-padding hidden state."""

    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 1)

    def score(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]
        last_index = attention_mask.sum(dim=1) - 1
        gathered = hidden[torch.arange(hidden.size(0), device=hidden.device), last_index]
        return self.head(gathered.to(self.head.weight.dtype)).squeeze(-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.score(input_ids, attention_mask)


def load_reward_backbone(model_name: str, device: torch.device, tokenizer, adapter: Path | None = None, trainable: bool = False):
    backbone = AutoModel.from_pretrained(model_name, dtype=dtype_for(device))
    match_tokenizer(backbone, tokenizer)
    # The rater reads hidden states. A causal-LM adapter expects a generate() method this backbone does not have.
    if adapter is None and trainable:
        backbone = get_peft_model(backbone, lora_config(TaskType.FEATURE_EXTRACTION))
    elif adapter is not None:
        adapter_dir = Path(adapter)
        if not (adapter_dir / "adapter_config.json").is_file():
            raise SystemExit(f"no reward adapter at {adapter_dir}")
        backbone = PeftModel.from_pretrained(backbone, str(adapter_dir), is_trainable=trainable)
    hidden = backbone.config.hidden_size
    model = RewardModel(backbone, hidden)
    model.to(device)
    if trainable:
        model.train()
    else:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
    return model


def save_reward(model: RewardModel, tokenizer, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(model.head.state_dict(), path / "reward_head.pt")


def load_reward(model_name: str, path: Path, device: torch.device, tokenizer) -> RewardModel:
    model = load_reward_backbone(model_name, device, tokenizer, adapter=path, trainable=False)
    state = torch.load(path / "reward_head.pt", map_location="cpu")
    model.head.load_state_dict(state)
    model.head.to(device=device, dtype=dtype_for(device))
    model.eval()
    return model


def completion_token_mask(input_ids: torch.Tensor, prompt_len: int, pad_id: int, eos_id: int) -> torch.Tensor:
    """True for generated tokens, including the first stop token and excluding padding.

    The chat prompt already contains end-of-turn tokens. Those must not count, or the
    whole completion is masked and the policy gradient is zero.
    """
    target = input_ids[:, 1:]
    positions = torch.arange(target.size(1), device=input_ids.device)
    is_completion = positions >= (prompt_len - 1)
    completion = is_completion.unsqueeze(0)
    not_pad = target.ne(pad_id)
    completion_eos = target.eq(eos_id) & completion
    after_eos = completion_eos.cumsum(dim=1) > 1
    return completion & not_pad & ~after_eos


def completion_logprobs(model, input_ids: torch.Tensor, prompt_len: int, pad_id: int, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Token log-probabilities and a mask over the generated completion."""
    outputs = model(input_ids=input_ids, attention_mask=input_ids.ne(pad_id).long())
    log_probs = torch.log_softmax(outputs.logits[:, :-1, :], dim=-1)
    target = input_ids[:, 1:]
    token_logp = log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)
    mask = completion_token_mask(input_ids, prompt_len, pad_id, eos_id)
    return token_logp, mask

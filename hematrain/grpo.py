"""Grouped online policy rollouts and clipped GRPO for causal language models.

The callable policy must accept (input_ids, attention_mask) and return logits
[B, T, V] (or an object with a .logits attribute). See docs/grpo.md.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

import torch
from torch import Tensor, nn

Forward = Callable[[Tensor, Tensor], Any]
DecodeForward = Callable[[Tensor, Tensor, Any], tuple[Tensor, Any]]
# All microbatches have the same number of complete prompt groups. These
# metrics are means over sequences or groups, never unweighted token averages.
POLICY_MEANS = (
    "loss",
    "reward_mean",
    "group_std_mean",
    "zero_std_group_fraction",
    "completion_length_mean",
    "ratio_mean",
    "clip_fraction",
    "kl",
)
_NUMBER = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/\d+)?(?!\w|\.\d)"
)


def _number(text: str, *, entire: bool) -> Fraction | None:
    # Bound work and avoid pathological integer conversions on untrusted text.
    if len(text) > 100_000:
        return None
    matches = list(_NUMBER.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    if entire and (match.start() != 0 or match.end() != len(text)):
        return None
    value = match.group().replace(",", "")
    if len(value) > 128:
        return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def score_answer(completion: str, reference: str) -> float:
    """Exact trimmed match scores 1; equivalent final numeric answer scores 0.75.

    Numeric credit requires a wholly numeric reference. The final numeric
    expression in the completion is compared as an exact rational number.
    """
    completion, reference = completion.strip(), reference.strip()
    if not completion or not reference:
        return 0.0
    if completion == reference:
        return 1.0
    target = _number(reference, entire=True)
    answer = _number(completion, entire=False)
    if target is not None and answer is not None and target == answer:
        return 0.75
    return 0.0


@dataclass
class Rollout:
    """Detached data for one batch. Rows are prompt-major, then generation-major."""

    input_ids: Tensor
    attention_mask: Tensor
    completion_mask: Tensor
    old_logps: Tensor
    advantages: Tensor
    rewards: Tensor
    temperature: float
    prompt_length: int
    num_generations: int
    ref_logps: Tensor | None
    texts: list[str]


@contextmanager
def _evaluation_mode(forward: Forward):
    # A module or its bound method is discoverable. For an opaque callable,
    # the caller must disable dropout on the underlying model.
    module = forward if isinstance(forward, nn.Module) else getattr(forward, "__self__", None)
    if not isinstance(module, nn.Module):
        yield
        return
    states = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in states:
            child.training = training


def _logits(forward: Forward, ids: Tensor, mask: Tensor) -> Tensor:
    out = forward(ids, mask)
    logits = out if isinstance(out, Tensor) else out.logits
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("forward must return logits with shape [batch, time, vocabulary]")
    return logits


def _selected_logps(logits: Tensor, tokens: Tensor, temperature: float) -> Tensor:
    return (
        torch.log_softmax(logits.float() / temperature, dim=-1)
        .gather(-1, tokens.unsqueeze(-1))
        .squeeze(-1)
    )


def _completion_logps(
    forward: Forward, ids: Tensor, mask: Tensor, prompt_length: int, temperature: float
) -> Tensor:
    out = forward(ids, mask)
    logits = out if isinstance(out, Tensor) else out.logits
    # A policy may return only the causal suffix needed for the completions.
    required = ids.shape[1] - prompt_length + 1
    if (
        logits.ndim != 3
        or logits.shape[0] != len(ids)
        or logits.shape[1] not in (required, ids.shape[1])
    ):
        raise ValueError("invalid full or completion-only logits")
    return _selected_logps(logits[:, -required:-1, :], ids[:, prompt_length:], temperature)


@torch.no_grad()
def make_rollout(
    forward: Forward,
    input_ids: Tensor,
    attention_mask: Tensor,
    references: Sequence[str],
    tokenizer: Any,
    *,
    num_generations: int = 4,
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
    reward_fn: Callable[[str, str], float] = score_answer,
    reference_forward: Forward | None = None,
    decode_forward: DecodeForward | None = None,
    skip_finished: bool = False,
) -> Rollout:
    """Sample independent completions for each left-padded prompt.

    Every rank must use the same max_new_tokens and reference_forward presence.
    By default all ranks make max_new_tokens policy calls. skip_finished is
    only safe when inference is deterministic and has no collectives. It keeps
    sampling the inactive rows to preserve the generator for the next batch.
    The optional reference is evaluated once on the complete sequence.
    An optional decode_forward receives full IDs, full mask, and its previous
    cache (initially None), and returns logits and the updated cache. It must
    call the same policy once per invocation, including after EOS.
    """
    if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask must have the same [batch, time] shape")
    batch, prompt_length = input_ids.shape
    if batch == 0 or prompt_length == 0 or len(references) != batch:
        raise ValueError("nonempty prompts and one reference per prompt are required")
    if input_ids.device != attention_mask.device:
        raise ValueError("input_ids and attention_mask must be on the same device")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must have dtype torch.long")
    if num_generations < 2 or max_new_tokens < 1:
        raise ValueError("num_generations must be >= 2 and max_new_tokens must be >= 1")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    valid = (attention_mask == 0) | (attention_mask == 1)
    if not bool(valid.all()) or not bool((attention_mask[:, -1] == 1).all()):
        raise ValueError("each prompt must end in a real token and use a binary mask")
    if bool((attention_mask[:, 1:] < attention_mask[:, :-1]).any()):
        raise ValueError("prompts must be left padded")
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    if not isinstance(eos_id, int) or not isinstance(pad_id, int):
        raise ValueError("tokenizer must define integer eos_token_id and pad_token_id")

    ids = input_ids.repeat_interleave(num_generations, dim=0)
    mask = attention_mask.to(dtype=torch.long).repeat_interleave(num_generations, dim=0)
    rows = ids.shape[0]
    active = torch.ones(rows, dtype=torch.bool, device=ids.device)
    step_logps, step_masks = [], []
    cache = None
    with _evaluation_mode(forward):
        for step in range(max_new_tokens):
            if not skip_finished or step == 0 or active.any():
                if decode_forward is None:
                    logits = _logits(forward, ids, mask)[:, -1, :]
                else:
                    decoded, cache = decode_forward(ids, mask, cache)
                    if (
                        not isinstance(decoded, Tensor)
                        or decoded.ndim != 3
                        or decoded.shape[0] != rows
                        or decoded.shape[1] < 1
                    ):
                        raise ValueError("decode_forward must return [batch, time, vocabulary] logits")
                    if cache is None:
                        raise ValueError("decode_forward must return a non-None cache")
                    logits = decoded[:, -1, :]
                logps = torch.log_softmax(logits.float() / temperature, dim=-1)
                probabilities = logps.exp()
            sampled = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
            sampled = torch.where(active, sampled, torch.full_like(sampled, pad_id))
            chosen = logps.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            step_logps.append(chosen.masked_fill(~active, 0))
            step_masks.append(active)
            ids = torch.cat((ids, sampled[:, None]), dim=1)
            mask = torch.cat((mask, active.to(mask.dtype)[:, None]), dim=1)
            active = active & (sampled != eos_id)
    completion_mask = torch.stack(step_masks, dim=1)
    old_logps = torch.stack(step_logps, dim=1)
    ref_logps = None
    if reference_forward is not None:
        with _evaluation_mode(reference_forward):
            ref_logps = _completion_logps(reference_forward, ids, mask, prompt_length, temperature)
        ref_logps = ref_logps.masked_fill(~completion_mask, 0).detach()

    completions = ids[:, prompt_length:].tolist()
    lengths = completion_mask.sum(dim=1).tolist()
    texts = [
        tokenizer.decode(tokens[:length], skip_special_tokens=True)
        for tokens, length in zip(completions, lengths, strict=True)
    ]
    rewards = torch.tensor(
        [float(reward_fn(text, references[i // num_generations])) for i, text in enumerate(texts)],
        dtype=torch.float32,
        device=ids.device,
    )
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("reward_fn must return finite values")
    grouped = rewards.view(batch, num_generations)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    advantages = (centered / (std + 1e-4)).reshape(-1)
    return Rollout(
        ids.detach(),
        mask.detach(),
        completion_mask.detach(),
        old_logps.detach(),
        advantages.detach(),
        rewards.detach(),
        temperature,
        prompt_length,
        num_generations,
        ref_logps,
        texts,
    )


def grpo_loss(
    forward: Forward,
    rollout: Rollout,
    *,
    clip_epsilon: float = 0.2,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return a differentiable per-sequence mean loss and detached local metrics.

    Reuse a rollout for multiple optimizer steps. beta > 0 requires reference
    log probabilities collected by make_rollout.
    """
    with _evaluation_mode(forward):
        new_logps = _completion_logps(
            forward,
            rollout.input_ids,
            rollout.attention_mask,
            rollout.prompt_length,
            rollout.temperature,
        )
    return grpo_objective(new_logps, rollout, clip_epsilon=clip_epsilon, beta=beta)


def grpo_objective(
    new_logps: Tensor,
    rollout: Rollout,
    *,
    clip_epsilon: float = 0.2,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Apply the same objective to ordinary or shared-prefix token scores."""
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and between 0 and 1")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if beta and rollout.ref_logps is None:
        raise ValueError("beta > 0 requires reference_forward during rollout")
    mask = rollout.completion_mask
    if new_logps.shape != mask.shape:
        raise ValueError("one log probability per rollout token is required")
    # Ignore padding before exponentiation so masked positions cannot overflow.
    log_ratio = (new_logps - rollout.old_logps).masked_fill(~mask, 0)
    ratio = log_ratio.clamp(max=80).exp()
    advantage = rollout.advantages[:, None]
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    )
    kl = torch.zeros_like(ratio)
    if beta:
        delta = (rollout.ref_logps - new_logps).masked_fill(~mask, 0)
        kl = delta.clamp(max=80).exp() - delta - 1
    lengths = mask.sum(dim=1).clamp_min(1)

    def sequence_mean(values: Tensor) -> Tensor:
        return (values.masked_fill(~mask, 0).sum(dim=1) / lengths).mean()

    loss = sequence_mean(-surrogate + beta * kl)
    with torch.no_grad():
        grouped = rollout.rewards.view(-1, rollout.num_generations)
        clipped = ((ratio > 1 + clip_epsilon) & (advantage > 0)) | (
            (ratio < 1 - clip_epsilon) & (advantage < 0)
        )

        def token_mean(values: Tensor) -> Tensor:
            return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

        metrics = {
            "loss": loss.detach(),
            "reward_mean": rollout.rewards.mean(),
            "reward_std": rollout.rewards.std(unbiased=False),
            "group_std_mean": grouped.std(dim=1, unbiased=False).mean(),
            "zero_std_group_fraction": (grouped.std(dim=1, unbiased=False) == 0).float().mean(),
            "completion_length_mean": lengths.float().mean(),
            "completion_tokens": mask.sum(),
            "sequence_count": torch.tensor(mask.shape[0], device=mask.device),
            "ratio_mean": sequence_mean(ratio).detach(),
            "clip_fraction": sequence_mean(clipped.float()).detach(),
            "kl": sequence_mean(kl).detach(),
            "token_logp_mean": token_mean(new_logps).detach(),
            "token_clip_fraction": token_mean(clipped.float()).detach(),
            "token_kl": token_mean(kl).detach(),
        }
    return loss, metrics

"""Share identical causal histories within one differentiable model invocation.

A node is identified by (parent, token). Its depth is its RoPE position.
Selecting a node more than once accumulates every target's gradient through
the same history. Never reuse activations across optimizer or policy changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# A four-dimensional SDPA mask is dense. Limit both the mask allocation and
# excess attention work before allocating it. Long or bushy trees run as rows.
MAX_NODES = 2048
CUDA_MAX_NODES = 512
MAX_INPUT = 65536


def check_model(config):
    rope = getattr(config, "rope_parameters", None) or {}
    if (
        config.model_type not in {"llama", "qwen2", "qwen3"}
        or config._attn_implementation != "sdpa"
        or config.attention_dropout != 0
        or any(kind != "full_attention" for kind in getattr(config, "layer_types", ()) or ())
        or rope.get("rope_type") not in {"default", "llama3", "linear"}
    ):
        raise ValueError(
            "prefix_sharing needs a full-attention Llama, Qwen2 or Qwen3 with SDPA, "
            "fixed RoPE and zero attention dropout"
        )


@dataclass
class PrefixBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    keep: torch.Tensor
    selectors: torch.Tensor

    def logits(self, model):
        result = model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            logits_to_keep=self.keep,
            use_cache=False,
        )
        return result.logits[0].float()

    def loss(self, model, labels):
        logits = self.logits(model).index_select(0, self.selectors)
        return F.cross_entropy(logits, labels, reduction="sum")

    def logps(self, model, rollout):
        logits = self.logits(model)
        valid = rollout.completion_mask
        targets = rollout.input_ids[:, rollout.prompt_length :][valid]
        values = (logits / rollout.temperature).log_softmax(-1)[self.selectors, targets]
        return values.new_zeros(valid.shape).masked_scatter(valid, values)


def pack(ids, mask, targets, device):
    """Map each selected next-token target to its predictor in row-major order.

    targets[:, i] selects the logit at position i for token i+1. Ignore the
    trailing input after the last predictor and either side's padding.
    """
    rows, width = ids.shape
    limit = CUDA_MAX_NODES if torch.device(device).type == "cuda" else MAX_NODES
    if rows < 2 or ids.numel() > MAX_INPUT or width > limit + 1:
        return None
    nodes = {}
    parents, tokens, positions = [], [], []
    projections, selectors = {}, []
    histories = 0
    for seq, bits, wanted in zip(ids.tolist(), mask.tolist(), targets.tolist(), strict=True):
        end = max((i + 1 for i, yes in enumerate(wanted) if yes), default=0)
        parent = -1
        for i in range(end):
            if not bits[i]:
                if wanted[i]:
                    raise ValueError("a masked token cannot predict a target")
                continue
            histories += 1
            key = (parent, seq[i])
            if key not in nodes:
                if len(nodes) == limit:
                    return None
                nodes[key] = len(nodes)
                parents.append(parent)
                tokens.append(seq[i])
                positions.append(0 if parent == -1 else positions[parent] + 1)
            parent = nodes[key]
            if wanted[i]:
                selectors.append(projections.setdefault(parent, len(projections)))

    count = len(tokens)
    # Do not trade a fused causal kernel for a dense mask just to trim
    # padding or one common BOS. Require at least 10% repeated histories.
    if not count or count * 10 > 9 * histories or count * count > 2 * rows * width * width:
        return None
    # New nodes are always allocated after their ancestors. Each query can see
    # itself and its complete ancestry, never the siblings of any ancestor.
    allowed = np.eye(count, dtype=np.bool_)
    for child, parent in enumerate(parents):
        if parent >= 0:
            allowed[child, : parent + 1] = allowed[parent, : parent + 1]
    return PrefixBatch(
        torch.tensor([tokens], device=device),
        torch.from_numpy(allowed)[None, None].to(device),
        torch.tensor([positions], device=device),
        torch.tensor(list(projections), device=device),
        torch.tensor(selectors, device=device),
    )


def pack_rollout(rollout):
    targets = F.pad(rollout.completion_mask, (rollout.prompt_length - 1, 0), value=False)
    return pack(rollout.input_ids, rollout.attention_mask, targets, rollout.input_ids.device)


class GroupedPolicy(torch.nn.Module):
    """Keep both pieces of a branched GRPO score in a single DDP forward.

    Only used for replicated, dropout-free policies in evaluation mode.
    Sharing inference-time caches across updates would cut off gradients and
    use stale weights. Instead build a new differentiable KV graph per call.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.config = base.config

    def forward(self, *, grouped=None, **kwargs):
        if grouped is None:
            return self.base(**kwargs)
        if self.training:
            raise RuntimeError("grouped scores require a deterministic evaluation policy")
        r = grouped
        ids, mask = r.input_ids, r.attention_mask
        p, g = r.prompt_length, r.num_generations
        positions = (mask.long().cumsum(-1) - 1).clamp_min_(0)
        # make_rollout guarantees prompt-major repeated rows. The first
        # distribution is common, even when the first actions are different.
        suffix = ids.shape[1] > p + 1
        prompt = self.base(
            input_ids=ids[::g, :p],
            attention_mask=mask[::g, :p],
            position_ids=positions[::g, :p],
            use_cache=suffix,
            logits_to_keep=1,
        )
        first = (prompt.logits[:, 0].float() / r.temperature).log_softmax(-1)
        chosen = first.gather(1, ids[:, p].reshape(-1, g)).reshape(-1, 1)
        if not suffix:
            return chosen

        # Pinned Transformers DynamicLayer uses differentiable repeat_interleave
        # and cat. Static, quantized and sliding caches are not interchangeable.
        from transformers import DynamicCache

        if not isinstance(prompt.cache, DynamicCache):
            raise TypeError("shared policy scores require a fresh DynamicCache")
        prompt.cache.batch_repeat_interleave(g)
        valid = r.completion_mask[:, 1:]
        tail = self.base(
            input_ids=ids[:, p:-1],
            attention_mask=mask[:, :-1],
            position_ids=positions[:, p:-1],
            cache=prompt.cache,
            use_cache=True,
            logits_to_keep=valid,
        )
        labels = ids[:, p + 1 :][valid]
        logps = (tail.logits.float() / r.temperature).log_softmax(-1)
        selected = logps.gather(-1, labels[:, None]).flatten()
        values = selected.new_zeros(valid.shape).masked_scatter(valid, selected)
        return torch.cat((chosen, values), dim=1)

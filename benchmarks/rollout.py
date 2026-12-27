"""Measure GRPO prompt sharing on a pinned local CPU model.

Compare the exact sampler at constant rollout budget. The prefix reference and
both cache paths project only the last token. No optimizer or backward pass.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import time
from pathlib import Path
from statistics import median

from benchmarks.pretrained import MODEL, REVISION, read_model

MODES = ("prefix", "cache", "shared")
GENERATIONS, LENGTH = 4, 12
# Set the gates before measuring, and refuse to time unmatched completions.
MAX_LOG_GAP, MAX_TV = 2e-4, 1e-4

PARCELS = (
    "On Monday a depot received 4 cartons. On Tuesday it received 7 cartons. "
    "Each carton contained 12 parcels, all of the same size. "
    "A driver picked up 6 of the parcels. "
)
QUESTIONS = (
    PARCELS + "How many parcels remained? Explain each step of your calculation.",
    PARCELS + "A second driver collected another 9 parcels in the evening. "
    "The remaining parcels were packed into boxes of 3. The staff had a separate supply of empty "
    "boxes and needed to know how many to bring. How many full boxes did they need? Explain.",
)
ANSWERS = ("126", "39")


def prompts(tokenizer):
    import torch

    sequences = [
        [
            tokenizer.bos_token_id,
            *tokenizer.encode(f"user\n{q}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False),
        ]
        for q in QUESTIONS
    ]
    lengths = [len(row) for row in sequences]
    size = max(lengths)
    ids = torch.full((len(sequences), size), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(sequences):
        ids[i, -len(row) :] = torch.tensor(row)
        mask[i, -len(row) :] = 1
    return ids, mask


def sample(model, tokenizer, ids, mask, name, seed, *, audit=False):
    import torch

    from hematrain.grpo import make_rollout
    from hematrain.training import _policy, decode_group

    def forward(tokens, attention):
        return _policy(model, tokens, attention, keep=1)

    probabilities = []

    def decode(tokens, attention, past):
        if name == "shared":
            logits, cache = decode_group(model, tokens, attention, past, GENERATIONS)
        elif name == "cache":
            out = _policy(model, tokens, attention, cache=past, decode=True, keep=1)
            logits, cache = out.logits, out.cache
        elif name == "prefix":
            # Opaque marker for the common sampler. Recompute the complete
            # growing prefix with no KV cache, but the same final projection.
            logits, cache = forward(tokens, attention).logits, True
        else:
            raise ValueError(name)
        if audit:
            probabilities.append(logits[:, -1].float().softmax(-1))
        return logits, cache

    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    result = make_rollout(
        forward,
        ids,
        mask,
        ANSWERS,
        tokenizer,
        num_generations=GENERATIONS,
        max_new_tokens=LENGTH,
        generator=generator,
        decode_forward=decode,
    )
    elapsed = time.perf_counter() - start
    return result, elapsed, probabilities


def check(reference, candidate, expected_probs, actual_probs):
    import torch

    for key in ("input_ids", "attention_mask", "completion_mask", "rewards", "advantages"):
        if not torch.equal(getattr(reference, key), getattr(candidate, key)):
            raise ValueError(f"unmatched {key}")
    gap = (reference.old_logps - candidate.old_logps).abs().max().item()
    if not math.isfinite(gap) or gap > MAX_LOG_GAP:
        raise ValueError(f"sampled action log probability gap {gap}")
    distances = []
    for t, (p, q) in enumerate(zip(expected_probs, actual_probs, strict=True)):
        active = reference.completion_mask[:, t]
        if active.any():
            tv = (0.5 * (p - q).abs().sum(-1))[active].max().item()
            if not math.isfinite(tv) or tv > MAX_TV:
                raise ValueError(f"next-token total variation {tv} at t={t}")
            distances.append(tv)
    return gap, max(distances, default=None)


def benchmark(model, tokenizer):
    ids, mask = prompts(tokenizer)
    trials = []
    # The warmup also checks the entire vocabulary on every live row.
    for i, order in enumerate([MODES, *itertools.permutations(MODES)]):
        runs = {m: sample(model, tokenizer, ids, mask, m, 40 + i, audit=i == 0) for m in order}
        expected, _, probs = runs["prefix"]
        valid = int(expected.completion_mask.sum())
        row = dict(seed=40 + i, order=order, valid_tokens=valid)
        for name in MODES:
            actual, elapsed, distribution = runs[name]
            gap, tv = check(expected, actual, probs, distribution)
            if i == 0:
                row[name] = dict(max_total_variation=tv, max_logp_gap=gap, distributions=valid)
            else:
                row[name] = dict(seconds=elapsed, tokens_per_second=valid / elapsed, max_logp_gap=gap)
        if i == 0:
            warmup = row
        else:
            trials.append(row)
    return {
        "prompt_tokens": mask.sum(1).tolist(),
        "generations": GENERATIONS,
        "decode_steps": LENGTH,
        "max_allowed_total_variation": MAX_TV,
        "max_allowed_logp_gap": MAX_LOG_GAP,
        "warmup": warmup,
        "trials": trials,
        "median_tokens_per_second": {
            m: median(r[m]["tokens_per_second"] for r in trials) for m in MODES
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    read_model(args.model)
    os.environ.update(
        HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"
    )
    import torch

    from hematrain.config import Train
    from hematrain.model import load

    torch.set_num_threads(1)
    cfg = Train(
        "", "", 1, model=str(args.model), mode="grpo", generations=GENERATIONS, max_new_tokens=LENGTH
    )
    model, tokenizer = load(cfg)
    result = {
        "snapshot": MODEL,
        "revision": REVISION,
        "device": "cpu",
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        **benchmark(model.eval(), tokenizer),
    }
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["prompt_tokens"], result["median_tokens_per_second"])


if __name__ == "__main__":
    main()

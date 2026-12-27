"""Compare long-prompt GRPO scoring and backward on identical sampled trajectories.

Sampling, rewards, optimizer steps and communication are excluded. The ordinary
path already projects only the suffix of each row.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import time
from pathlib import Path
from statistics import median

from .compare import write_new
from .pretrained import MODEL, REVISION, read_model
from .rollout import MAX_LOG_GAP, PARCELS, QUESTIONS

LENGTHS = (256, 512, 1024)
GENERATIONS, ACTIONS = 4, 32
MAX_GRAD_ERROR, MAX_LOSS_GAP = 0.001, 0.00001


def trajectory(policy, tokenizer, width):
    import torch

    from hematrain.grpo import make_rollout
    from hematrain.training import _policy, decode_group

    # Keep the question intact when truncating background.
    text = "user\n" + PARCELS * 32 + QUESTIONS[0] + "<|im_end|>\n<|im_start|>assistant\n"
    tokens = tokenizer.encode(text, add_special_tokens=False)
    ids = torch.tensor([[tokenizer.bos_token_id, *tokens[1 - width :]]])
    if ids.shape[1] != width:
        raise ValueError("prompt shorter than requested")

    def forward(tokens, mask):
        return _policy(policy, tokens, mask, keep=ACTIONS + 1)

    # A length reward only provides a non-zero gradient for this timing fixture.
    result = make_rollout(
        forward,
        ids,
        torch.ones_like(ids),
        [""],
        tokenizer,
        num_generations=GENERATIONS,
        max_new_tokens=ACTIONS,
        temperature=1.0,
        generator=torch.Generator().manual_seed(42),
        reward_fn=lambda text, _: float(len(text)),
        decode_forward=lambda tokens, mask, cache: decode_group(
            policy, tokens, mask, cache, GENERATIONS
        ),
    )
    if not result.advantages.any():
        raise ValueError("all completions received the same length reward")
    return result


def evaluate(policy, rollout, params, shared):
    import torch

    from hematrain.grpo import _completion_logps, grpo_objective
    from hematrain.training import _policy

    policy.zero_grad(set_to_none=True)
    start = time.perf_counter()
    if shared:
        scores = policy(grouped=rollout)
    else:
        scores = _completion_logps(
            lambda tokens, mask: _policy(policy, tokens, mask, keep=ACTIONS + 1),
            rollout.input_ids,
            rollout.attention_mask,
            rollout.prompt_length,
            rollout.temperature,
        )
    loss, _ = grpo_objective(scores, rollout)
    loss.backward()
    seconds = time.perf_counter() - start
    gradients = torch.cat([p.grad.flatten() for p in params])
    return seconds, float(loss.detach()), scores.detach()[rollout.completion_mask], gradients


def measure(policy, tokenizer, width):
    rollout = trajectory(policy, tokenizer, width)
    params = [p for p in policy.parameters() if p.requires_grad]
    trials = []
    for i in range(7):
        order = (False, True) if i % 2 else (True, False)
        result = {shared: evaluate(policy, rollout, params, shared) for shared in order}
        a, b = result[False], result[True]
        log_gap = float((a[2] - b[2]).abs().max())
        loss_gap = abs(a[1] - b[1])
        relative = float((a[3] - b[3]).norm() / a[3].norm())
        if not (log_gap <= MAX_LOG_GAP and loss_gap <= MAX_LOSS_GAP and relative <= MAX_GRAD_ERROR):
            raise RuntimeError(
                f"unmatched GRPO update at length {width}: {log_gap}, {loss_gap}, {relative}"
            )
        if i:
            trials.append(
                dict(
                    shared_first=order[0],
                    rows_seconds=a[0],
                    shared_seconds=b[0],
                    max_logp_gap=log_gap,
                    loss_gap=loss_gap,
                    relative_gradient_error=relative,
                )
            )
    return dict(
        prompt_tokens=width,
        valid_tokens=int(rollout.completion_mask.sum()),
        trajectory_sha256=hashlib.sha256(rollout.input_ids.numpy().tobytes()).hexdigest(),
        gradient_elements=sum(p.numel() for p in params),
        trials=trials,
        paired_median=median(t["rows_seconds"] / t["shared_seconds"] for t in trials),
    )


def verify(record):
    if (
        record["snapshot"] != MODEL
        or record["revision"] != REVISION
        or record["generations"] != GENERATIONS
        or record["max_new_tokens"] != ACTIONS
        or record["device"] != "cpu"
        or record["threads"] != 1
    ):
        raise ValueError("unexpected GRPO benchmark workload")
    for width, run in zip(LENGTHS, record["runs"], strict=True):
        trials = run["trials"]
        if (
            run["prompt_tokens"] != width
            or run["gradient_elements"] != 460800
            or not GENERATIONS <= run["valid_tokens"] <= GENERATIONS * ACTIONS
            or len(run["trajectory_sha256"]) != 64
            or [t["shared_first"] for t in trials] != [False, True] * 3
            or any(
                not (
                    0 < t["rows_seconds"] < math.inf
                    and 0 < t["shared_seconds"] < math.inf
                    and 0 <= t["max_logp_gap"] <= MAX_LOG_GAP
                    and 0 <= t["loss_gap"] <= MAX_LOSS_GAP
                    and 0 <= t["relative_gradient_error"] <= MAX_GRAD_ERROR
                )
                for t in trials
            )
            or run["paired_median"] != median(t["rows_seconds"] / t["shared_seconds"] for t in trials)
        ):
            raise ValueError("invalid GRPO benchmark comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True, help="seed 42 DDP SFT export")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("use a new report name in an existing directory")
    read_model(args.model)
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    from hematrain.config import Train
    from hematrain.model import load
    from hematrain.prefix import GroupedPolicy

    torch.set_num_threads(1)
    cfg = Train(
        "",
        "",
        1,
        model=str(args.model),
        mode="grpo",
        max_length=max(LENGTHS),
        max_new_tokens=ACTIONS,
        adapter=str(args.adapter),
        prefix_sharing=True,
        generations=GENERATIONS,
    )
    base, tokenizer = load(cfg)
    model = GroupedPolicy(base).eval()
    with (args.adapter / "adapter_model.safetensors").open("rb") as stream:
        initial = hashlib.file_digest(stream, "sha256").hexdigest()
    record = dict(
        snapshot=MODEL,
        revision=REVISION,
        initial_adapter_sha256=initial,
        device="cpu",
        threads=1,
        platform=platform.platform(),
        torch=str(torch.__version__),
        generations=GENERATIONS,
        max_new_tokens=ACTIONS,
        runs=[],
    )
    for width in LENGTHS:
        record["runs"].append(measure(model, tokenizer, width))
        print(f"Verified {width} prompt tokens", flush=True)
    verify(record)
    write_new(args.report, record)


if __name__ == "__main__":
    main()

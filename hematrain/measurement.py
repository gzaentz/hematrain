"""Opt-in benchmark timing. No extra collectives for ordinary training."""

import hashlib
import time

import torch
import torch.distributed as dist

from .distributed import emit, gather


class Measurement:
    """Synchronize both boundaries and attest sampled actions on every rank."""

    def __init__(self, cfg, device):
        self.warmup = cfg.benchmark_warmup
        self.end = cfg.steps - 1  # leave saving and export outside the interval
        self.device = device
        self.start = None
        self.actions = hashlib.sha256() if cfg.mode == "grpo" else None

    def observe(self, rollout):
        # Include warmup. Prompt text and decoded output never enter the log.
        actions = rollout.input_ids[:, rollout.prompt_length :]
        for value in (actions, rollout.completion_mask, rollout.rewards):
            self.actions.update(str(tuple(value.shape)).encode("ascii"))
            self.actions.update(value.detach().cpu().contiguous().numpy().tobytes())

    def boundary(self, step):
        if step == self.warmup:
            dist.barrier()
            self.start = time.perf_counter()
        elif step == self.end:
            dist.barrier()
            elapsed = torch.tensor(
                time.perf_counter() - self.start, device=self.device, dtype=torch.float64
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            fields = {}
            if self.actions is not None:
                raw = torch.tensor(list(self.actions.digest()), device=self.device, dtype=torch.uint8)
                parts = gather(raw)
                fields["action_sha256"] = hashlib.sha256(
                    b"".join(bytes(p.tolist()) for p in parts)
                ).hexdigest()
            if dist.get_rank() == 0:
                emit(
                    "benchmark",
                    warmup=self.warmup,
                    steps=step - self.warmup,
                    world=dist.get_world_size(),
                    seconds=elapsed.item(),
                    **fields,
                )

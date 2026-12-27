"""Synchronous DiLoCo on LoRA coordinates. Only replica leaders cross hosts."""

from __future__ import annotations

import time
from datetime import timedelta

import torch
import torch.distributed as dist

from .distributed import agreement, synchronize
from .grpo import POLICY_MEANS
from .model import _adapter_digest
from .progress import progressed


class Replicas:
    """All ranks create groups in the same order, including nonparticipants."""

    def __init__(self, plan, timeout):
        self.width = plan["replica_workers"]
        self.count = plan["replicas"]
        self.slot, offset = divmod(dist.get_rank(), self.width)
        self.is_leader = offset == 0
        self.source = self.slot * self.width
        if self.count * self.width != dist.get_world_size() or plan["workers"] % self.width:
            raise ValueError("replica must be contained within a host")
        if self.count == 1:
            self.local = dist.group.WORLD
            self.leaders = None
            return
        limit = timedelta(seconds=timeout)
        heads = list(range(0, dist.get_world_size(), self.width))
        for head in heads:
            group = dist.new_group(list(range(head, head + self.width)), timeout=limit)
            if head == self.source:
                self.local = group
        self.leaders = dist.group.WORLD if self.width == 1 else dist.new_group(heads, timeout=limit)

    def gather_cpu(self, flat):
        """Gather packed per-replica state at commit only. Bound accelerator staging."""
        if not self.is_leader:
            return None
        if self.count == 1:
            return flat.cpu().unsqueeze(0)
        result = torch.empty((self.count, flat.numel()), dtype=flat.dtype) if self.slot == 0 else None
        chunk = min(1 << 20, (32 << 20) // (self.count * flat.element_size()))
        for start in range(0, flat.numel(), chunk):
            part = flat[start : start + chunk].contiguous()
            buffers = [torch.empty_like(part) for _ in range(self.count)] if result is not None else None
            dist.gather(part, gather_list=buffers, dst=0, group=self.leaders)
            if result is not None:
                for i, tensor in enumerate(buffers):
                    result[i, start : start + chunk].copy_(tensor)
            progressed()
        return result


def pack_adam(optimizer, params):
    """Uniform FP32 AdamW, one flat record per replica with exact step scalars."""
    items = []
    steps = []
    for p in params:
        state = optimizer.state[p]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("expected a complete AdamW state for every LoRA parameter")
        items.extend([state["exp_avg"].reshape(-1), state["exp_avg_sq"].reshape(-1)])
        steps.append(state["step"])
    items.append(torch.stack(steps).to(params[0].device))
    if any(t.dtype != torch.float32 for t in items):
        raise ValueError("DiLoCo requires FP32 AdamW state")
    return torch.cat(items)


def unpack_adam(optimizer, params, row):
    if row.dtype != torch.float32 or row.shape != (2 * sum(p.numel() for p in params) + len(params),):
        raise ValueError("invalid DiLoCo inner optimizer layout")
    if not torch.isfinite(row).all():
        raise ValueError("non-finite inner optimizer state")
    start = 0
    steps = row[-len(params) :]
    for p, step in zip(params, steps, strict=True):
        state = {"step": step.detach().cpu().clone()}
        for key in ("exp_avg", "exp_avg_sq"):
            n = p.numel()
            state[key] = row[start : start + n].reshape_as(p).to(p.device, copy=True)
            start += n
        optimizer.state[p] = state


@torch.no_grad()
def nesterov(anchor, velocity, delta, *, lr, momentum):
    """SGD with zero dampening, applied to the shared start of the window."""
    velocity.mul_(momentum).add_(delta)
    delta.add_(velocity, alpha=momentum)
    anchor.add_(delta, alpha=-lr)


def window_sums(updates, *, grpo):
    """Include all inner batches in one small outer stats reduction."""
    values = [sum(x["tokens"] for x in updates), sum(x["grad_norm"] for x in updates)]
    if grpo:
        values.extend(
            sum(x[key] for x in updates) for key in (*POLICY_MEANS, "sequence_count", "rollout_seconds")
        )
    else:
        values.append(sum(x["loss"] * x["tokens"] for x in updates))
    return values


def window_summary(values, replicas, steps, *, grpo):
    tokens, norms, *fields = values
    count = replicas * steps
    result = {"tokens": int(tokens), "grad_norm": norms / count}
    if grpo:
        result.update({k: v / count for k, v in zip(POLICY_MEANS, fields[:-2], strict=True)})
        result["sequence_count"] = int(fields[-2])
        # Mean total rollout time on one replica leader during the window.
        result["rollout_seconds"] = fields[-1] / replicas
    else:
        result["loss"] = fields[0] / tokens
    return result


class DiLoCo:
    """Persistent inner AdamW per logical slot and a common outer Nesterov state."""

    def __init__(self, base, optimizer, groups, cfg, saved):
        self.cfg, self.groups, self.optimizer = cfg, groups, optimizer
        named = {k: p for k, p in base.named_parameters() if p.requires_grad}
        self.names, self.params = list(named), list(named.values())
        if any(p.dtype != torch.float32 for p in self.params):
            raise ValueError("DiLoCo requires FP32 trainable LoRA parameters")
        self.device = self.params[0].device
        agreement(_adapter_digest(named), self.device, "initial LoRA coordinates")
        self.anchor = torch.nn.utils.parameters_to_vector(self.params).detach()
        self.velocity = torch.zeros_like(self.anchor)
        self.reset_inner = False
        if saved:
            state = saved["optimizer_state"]
            if state["names"] != self.names or state["velocity"].shape != self.anchor.shape:
                raise ValueError("DiLoCo optimizer layout changed")
            self.velocity.copy_(state["velocity"])
            rows = state["inner"]
            if rows.shape[0] != groups.count or state["replica_workers"] != groups.width:
                # A changed partition has no unambiguous per-replica Adam history.
                self.reset_inner = True
            else:
                unpack_adam(optimizer, self.params, rows[groups.slot])

    def snapshot(self):
        rows = (
            self.groups.gather_cpu(pack_adam(self.optimizer, self.params))
            if self.groups.is_leader
            else None
        )
        if rows is None:
            return {}
        return {
            "velocity": self.velocity.cpu(),
            "inner": rows,
            "names": self.names,
            "replica_workers": self.groups.width,
        }

    @torch.no_grad()
    def synchronize(self, updates):
        """One FP32 adapter-delta and one small metrics reduction per window."""
        groups = self.groups
        synchronize(self.device)
        start = time.perf_counter()
        delta = self.anchor - torch.nn.utils.parameters_to_vector(self.params)
        grpo = self.cfg.mode == "grpo"
        metrics = torch.tensor(
            window_sums(updates, grpo=grpo),
            device=self.device,
            dtype=torch.float64,
        )
        if groups.is_leader and groups.count > 1:
            dist.all_reduce(delta, group=groups.leaders)
            delta.div_(groups.count)
            dist.all_reduce(metrics, group=groups.leaders)
        if groups.width > 1:
            dist.broadcast(delta, src=groups.source, group=groups.local)
            dist.broadcast(metrics, src=groups.source, group=groups.local)
        nesterov(
            self.anchor, self.velocity, delta, lr=self.cfg.outer_lr, momentum=self.cfg.outer_momentum
        )
        if not torch.isfinite(self.anchor).all():
            raise ValueError("non-finite DiLoCo update")
        start_at = 0
        for p in self.params:
            p.copy_(self.anchor[start_at : start_at + p.numel()].view_as(p))
            start_at += p.numel()
        synchronize(self.device)
        return {
            **window_summary(metrics.tolist(), groups.count, len(updates), grpo=grpo),
            "local_steps": len(updates),
            "replicas": groups.count,
            "sync_seconds": time.perf_counter() - start,
            "delta_bytes_per_leader": delta.nbytes if groups.count > 1 else 0,
        }

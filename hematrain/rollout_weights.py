"""Keep selected FSDP2 units gathered during a no-grad rollout only."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor


@dataclass(frozen=True)
class RetentionPlan:
    """Padded gathered sizes in bytes, indexed in model traversal order."""

    units: tuple[FSDPModule, ...]
    sizes: tuple[int, ...]
    selected: tuple[int, ...]

    @property
    def retained_bytes(self):
        return sum(self.sizes[i] for i in self.selected)


def _gather_bytes(p):
    # distributed.wrap uses Shard(0) or (Replicate(), Shard(0)).
    # FSDP's gathered buffer reserves the same rows on every shard even if
    # the last shard has fewer rows. Replicas share the same per-rank cost.
    size = p.numel()
    if isinstance(p, DTensor) and size:
        shards = p.device_mesh.size(mesh_dim=p.device_mesh.ndim - 1)
        size += (-p.size(0) % shards) * (size // p.size(0))
    return size * p.element_size()


def plan_retention(model, budget_bytes=0):
    """Choose whole units once, before any gathering. Zero permits the full model.

    The root accounts for embeddings and the vocabulary head. Nested blocks
    own their own parameters. DTensor.numel() is global. Count tied weights
    only once and charge their storage dtype even if forward uses fewer bytes.
    Temporary gathers, local shards and the KV cache are outside this budget.
    """
    units = tuple(m for m in model.modules() if isinstance(m, FSDPModule))
    if not units or units[0] is not model:
        raise ValueError("rollout weight retention needs an FSDP root")
    seen = set()
    sizes = [0] * len(units)
    for i in reversed(range(len(units))):
        for p in units[i].parameters():
            if id(p) not in seen:
                sizes[i] += _gather_bytes(p)
                seen.add(id(p))
    remaining = budget_bytes or sum(sizes)
    selected = []
    # Largest fitting units first, with stable module order breaking ties.
    for i in sorted(range(len(units)), key=sizes.__getitem__, reverse=True):
        if 0 < sizes[i] <= remaining:
            selected.append(i)
            remaining -= sizes[i]
    if not selected:
        raise ValueError("rollout_weight_budget_mib cannot fit one FSDP unit")
    return RetentionPlan(units, tuple(sizes), tuple(selected))


@contextmanager
def retain_for_decode(model, plan=None):
    """Reshard before the next adapter swap or backward, also after a failure.

    distributed.wrap sets reshard_after_forward=True on every FSDP unit.
    A failed forward needs a reset, which discards pending gradients. Use
    only for rollouts before any backward pass.
    """
    if not isinstance(model, FSDPModule):
        yield
        return

    if plan is None:
        plan = plan_retention(model)
    if plan.units[0] is not model:
        raise ValueError("rollout plan belongs to another model")
    try:
        for i in plan.selected:
            plan.units[i].set_reshard_after_forward(False, recurse=False)
        with torch.no_grad():
            yield
    except BaseException:
        # A failed forward can leave FSDP in FORWARD state, where reshard()
        # alone may be a no-op. The public reset also clears iteration hooks.
        model.reset_iter_state()
        raise
    finally:
        model.set_reshard_after_forward(True)
        for unit in plan.units:
            unit.reshard()

"""Collectives, model wrapping and adapter-only FSDP2 state transfer."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import Train
from .network import bind_fabric, listen_fd
from .progress import progressed, pulse


def emit(event: str, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False, separators=(",", ":")), flush=True)


def connect(cfg: Train, plan: dict, slot: int, local_rank: int) -> torch.device:
    rank = slot * plan["workers"] + local_rank
    master = bind_fabric(plan, slot)
    os.environ.update(
        MASTER_ADDR=master,
        MASTER_PORT=str(plan["port"]),
        RANK=str(rank),
        WORLD_SIZE=str(plan["world"]),
        LOCAL_RANK=str(local_rank),
    )
    device = torch.device(cfg.device)
    if cfg.device == "cuda":
        if not dist.is_nccl_available() or torch.cuda.device_count() < plan["workers"]:
            raise ValueError("CUDA requires NCCL and one visible GPU per local rank")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("bfloat16 is unavailable on this GPU")
    timeout = timedelta(seconds=cfg.timeout_seconds)
    store = dist.TCPStore(
        master,
        plan["port"],
        plan["world"],
        rank == 0,
        timeout=timeout,
        master_listen_fd=listen_fd(master, plan["port"]) if rank == 0 else None,
    )
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        timeout=timeout,
        store=store,
        rank=rank,
        world_size=plan["world"],
        device_id=device if device.type == "cuda" else None,
    )
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gather(local: torch.Tensor) -> list[torch.Tensor]:
    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.contiguous())
    return parts


def agreement(digest: str, device, subject: str):
    fingerprints = gather(torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8, device=device))
    if any(not torch.equal(t, fingerprints[0]) for t in fingerprints):
        raise ValueError(f"ranks disagree about {subject}")


def probe(device: torch.device):
    """Validate every element, then time warmed collectives at the slowest rank."""
    rank, world = dist.get_rank(), dist.get_world_size()
    for size in (1, max(1, min(262144, (32 << 20) // (4 * world)))):
        payload = torch.full((size,), rank + 1, dtype=torch.float32, device=device)
        for name in ("all_reduce", "all_gather"):
            slots = [torch.empty_like(payload) for _ in range(world)] if name == "all_gather" else []
            times = []
            for i in range(8):
                buf = payload.clone()
                dist.barrier()
                synchronize(device)
                start = time.perf_counter()
                if name == "all_reduce":
                    dist.all_reduce(buf)
                else:
                    dist.all_gather(slots, buf)
                synchronize(device)
                elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                if name == "all_reduce":
                    if not (buf == world * (world + 1) // 2).all():
                        raise RuntimeError("all_reduce returned incorrect values")
                elif any(not (t == j + 1).all() for j, t in enumerate(slots)):
                    raise RuntimeError("all_gather returned incorrect values")
                if i >= 2:
                    times.append(elapsed.item())
                pulse()
            if rank == 0:
                emit(
                    "probe",
                    collective=name,
                    backend=dist.get_backend(),
                    world=world,
                    bytes_per_input=4 * size,
                    median_ms=statistics.median(times) * 1000,
                    worst_ms=max(times) * 1000,
                    trials=len(times),
                )


def replica_digest(model):
    """Hash loaded tensors in registration order, including buffers and aliasing."""
    digest = hashlib.sha256()
    seen = {}
    for kind, items in (
        ("parameter", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    ):
        for name, value in items:
            original = seen.get(id(value))
            fields = (
                kind,
                name,
                original,
                value.shape,
                value.stride(),
                str(value.dtype),
                value.requires_grad,
            )
            digest.update(json.dumps(fields, separators=(",", ":")).encode() + b"\0")
            if original is not None:
                continue
            seen[id(value)] = name
            # Look at the bytes before device transfer. Avoid a model-sized
            # flatten, and handle bf16 without a NumPy numerical conversion.
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            data = memoryview(raw.numpy())
            for start in range(0, len(data), 8 << 20):
                digest.update(data[start : start + (8 << 20)])
                progressed()
    return digest.hexdigest()


def wrap(base, cfg: Train, device, plan, *, group=None):
    if cfg.strategy in ("ddp", "diloco"):
        if dist.get_world_size() > 1:
            # DDP init_sync=False requires identical parameter order, weights
            # and buffers. Compare materialized state, not only snapshot paths.
            agreement(replica_digest(base), device, "loaded model tensors")
        base.to(device)
        if cfg.mode == "grpo" and cfg.prefix_sharing:
            from .prefix import GroupedPolicy

            base = GroupedPolicy(base)
        if dist.get_world_size(group) == 1:
            return base
        ddp = DDP(
            base,
            device_ids=[device.index] if device.type == "cuda" else None,
            process_group=group,
            init_sync=False,
            forward_sync_buffers=False,
            gradient_as_bucket_view=True,
            batched_grad_copy=True,
        )
        if cfg.gradient_compression == "fp16":
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook

            # The built-in hook pre-divides by group size and restores the
            # original bucket dtype. No codec state has to be checkpointed.
            ddp.register_comm_hook(ddp.process_group, fp16_compress_hook)
        elif cfg.gradient_compression in ("int8", "int12"):
            from .quantized import attach_quantized

            attach_quantized(ddp, cfg.gradient_compression)
        return ddp

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if cfg.strategy == "hsdp" and plan["replicas"] > 1:
        # Ranks are host-major. A shard group can never straddle two hosts.
        mesh = init_device_mesh(
            device.type,
            (plan["replicas"], plan["replica_workers"]),
            mesh_dim_names=("replicate", "shard"),
        )
    else:
        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    classes = set(base.get_base_model()._no_split_modules or [])
    blocks = [layer for layer in base.modules() if type(layer).__name__ in classes]
    if not blocks:
        raise ValueError("model does not identify transformer blocks for FSDP2")
    policy = MixedPrecisionPolicy(param_dtype=getattr(torch, cfg.dtype), reduce_dtype=torch.float32)
    from .sharded import BlockReader

    reader = BlockReader(base, cfg.model) if cfg.model != "tiny" else None
    for layer in reversed(blocks):
        if reader is not None:
            reader.materialize(layer)
        fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    if reader is not None:
        reader.materialize(base)
        reader.check_complete(base)
    fully_shard(base, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    return base


@contextmanager
def accumulate(model, final: bool):
    if final:
        yield
    elif isinstance(model, DDP):
        with model.no_sync():
            yield
    elif hasattr(model, "set_requires_gradient_sync"):
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        yield


def _full(t):
    if isinstance(t, DTensor):
        t = t.full_tensor()
    return t.detach().cpu() if torch.is_tensor(t) else t


def _like(tensor, param):
    if isinstance(param, DTensor):
        return distribute_tensor(
            tensor.to(param.device), device_mesh=param.device_mesh, placements=param.placements
        )
    return tensor.to(param.device)


def snapshot(base, optimizer):
    # All ranks materialize LoRA and its moments in the same order. Never gather
    # a full frozen backbone just to save a small adapter.
    adapter = {name: _full(p) for name, p in base.named_parameters() if p.requires_grad}
    if optimizer is None:
        return adapter, {}
    state = optimizer.state_dict()
    state["state"] = {i: {k: _full(v) for k, v in entry.items()} for i, entry in state["state"].items()}
    return adapter, state


@torch.no_grad()
def restore(base, optimizer, saved):
    params = {name: p for name, p in base.named_parameters() if p.requires_grad}
    if set(params) != set(saved["adapter_state"]):
        raise ValueError("adapter parameters changed since the checkpoint")
    for name, p in params.items():
        value = saved["adapter_state"][name]
        if p.shape != value.shape or p.dtype != value.dtype:
            raise ValueError(f"adapter layout changed for {name}")
        p.copy_(_like(value, p))
    if optimizer is None:
        return
    state = saved["optimizer_state"]
    for group, current in zip(state["param_groups"], optimizer.param_groups, strict=True):
        for i, p in zip(group["params"], current["params"], strict=True):
            for key, value in state["state"].get(i, {}).items():
                if torch.is_tensor(value) and value.ndim:
                    state["state"][i][key] = _like(value, p)
    optimizer.load_state_dict(state)


def rng_snapshot(device):
    states = {"cpu": gather(torch.get_rng_state().to(device))}
    if device.type == "cuda":
        states["cuda"] = gather(torch.cuda.get_rng_state(device).to(device))
    return {name: [part.cpu() for part in parts] for name, parts in states.items()}


def rng_restore(states, device, seed, step):
    if states is None or len(states["cpu"]) != dist.get_world_size():
        # A changed world cannot be bit-identical, so derive distinct streams.
        torch.manual_seed(seed + dist.get_rank() + (step << 20))
        return
    torch.set_rng_state(states["cpu"][dist.get_rank()])
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"][dist.get_rank()], device)

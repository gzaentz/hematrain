"""Synchronous data-parallel LoRA and on-policy GRPO with commit-boundary recovery."""

from __future__ import annotations

import fcntl
import json
import os
import re
import resource
import shutil
import stat
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import __version__
from .checkpoint import CheckpointStore, CheckpointWriter, fingerprint_run
from .config import Train
from .data import BatchStream, JsonlDataset
from .diloco import DiLoCo, Replicas
from .distributed import (
    accumulate,
    agreement,
    emit,
    restore,
    rng_restore,
    rng_snapshot,
    snapshot,
    synchronize,
    wrap,
)
from .grpo import POLICY_MEANS, _completion_logps, grpo_objective, make_rollout
from .measurement import Measurement
from .model import (
    SELECTIVE_MODELS,
    _ensure_output_directory,
    _export_root,
    _publish_directory,
    _sync_directory,
    base_identity,
    directory_digest,
    export,
    load,
)
from .prefix import pack, pack_rollout
from .progress import progressed, pulse
from .rollout_weights import plan_retention, retain_for_decode


@contextmanager
def _owned_file(path: Path, flags: int):
    fd = os.open(path, flags | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o022:
            raise ValueError(f"expected a private regular file: {path}")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def lease(root: Path, *, wait_seconds=0):
    """Claim an empty directory, or lock and renew a previously claimed one."""
    _ensure_output_directory(root)
    if root.stat().st_mode & 0o022:
        raise ValueError("the training output must not be writable by group or others")
    name = root / ".writer"
    if not os.path.lexists(name) and any(root.iterdir()):
        raise ValueError("new output directory must be empty")
    with _owned_file(name, os.O_RDWR) as lock:
        # A crashed NFS client may retain its lock until its server lease
        # expires. Wait only during recovery. Never break a live writer's lock.
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("another writer already owns the output directory") from exc
                time.sleep(min(1.0, remaining))
        marker = os.read(lock, 128)
        if marker:
            if not re.fullmatch(rb"hematrain-v1:[0-9a-f]{32}", marker):
                raise ValueError("unrecognized output ownership marker")
        elif any(p != name for p in root.iterdir()):
            raise ValueError("new output directory must be empty")
        # A fixed-size rewrite avoids an empty lease if the process is killed.
        token = b"hematrain-v1:" + uuid.uuid4().hex.encode()
        if os.pwrite(lock, token, 0) != len(token):
            raise OSError("short lease write")
        os.fsync(lock)
        # Discover an unsupported filesystem before doing any model work.
        with tempfile.TemporaryDirectory(prefix=".storage-test-", dir=root) as folder:
            source, target = Path(folder) / "pending", Path(folder) / "published"
            source.mkdir()
            _publish_directory(source, target)
            _sync_directory(Path(folder))
        _sync_directory(root)
        yield


def append_metrics(root, record):
    with _owned_file(root / "metrics.jsonl", os.O_WRONLY | os.O_APPEND) as fd:
        line = (json.dumps(record, allow_nan=False) + "\n").encode()
        if os.write(fd, line) != len(line):
            raise OSError("short metrics write")


@contextmanager
def writer(root: Path, device, *, wait_seconds=0):
    """Hold one rank-zero lease through export. Prove the directory is shared."""
    with lease(root, wait_seconds=wait_seconds) if dist.get_rank() == 0 else nullcontext():
        dist.barrier()
        with (root / ".writer").open("r") as marker_file:
            marker = marker_file.read(128)
            if dist.get_rank() != 0:
                try:
                    fcntl.flock(marker_file, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise ValueError("output lock is not visible across nodes")
        agreement(fingerprint_run({"lease": marker}), device, "shared output")
        yield


def _selective(model):
    return getattr(getattr(model, "module", model).config, "model_type", None) in SELECTIVE_MODELS


def _policy(model, ids, mask, *, cache=None, decode=False, keep=0):
    positions = (mask.long().cumsum(-1) - 1).clamp_min_(0)
    if cache is not None:
        ids = ids[:, -1:]
        positions = positions[:, -1:]
    options = {}
    if _selective(model):
        # A strided multi-row suffix can dispatch a batched matmul that
        # expands the vocabulary head on Linux CPU. Gather the small hidden
        # slice instead. Keep the scalar decode and full-sequence fast paths.
        if (
            sys.platform == "linux"
            and ids.device.type == "cpu"
            and ids.size(0) > 1
            and 1 < keep < ids.size(1)
        ):
            keep = torch.arange(ids.size(1) - keep, ids.size(1), device=ids.device)
        options["logits_to_keep"] = keep
    return model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        use_cache=decode,
        cache=cache,
        **options,
    )


def decode_group(model, ids, mask, cache, generations):
    """Evaluate each prompt once, then fan out the KV cache for sampling."""
    shared = cache is None and _selective(model)
    if shared:
        ids, mask = ids[::generations], mask[::generations]
    out = _policy(model, ids, mask, decode=True, cache=cache, keep=1)
    logits = out.logits[:, -1:]
    if shared:
        out.cache.batch_repeat_interleave(generations)
        logits = logits.repeat_interleave(generations, dim=0)
    progressed()
    return logits, out.cache


def supervised_loss(model, batch, device, *, prefix_sharing=False):
    targets = batch["labels"][:, 1:]
    valid = targets.ne(-100)
    if prefix_sharing:
        tree = pack(batch["input_ids"], batch["attention_mask"], valid, device)
        if tree is not None:
            return tree.loss(model, targets[valid].to(device))
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    if _selective(model):
        # Transformers 5 accepts a boolean mask before the vocabulary projection.
        # Do not allocate prompt / padding logits for completion-only tuning.
        positions = F.pad(valid, (0, 1), value=False).to(device)
        logits = model(
            input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=positions
        ).logits
        labels = targets[valid].to(device)
    else:
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
        labels = targets.to(device)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum"
    )


def _update(model, optimizer, clip):
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        clip,
        error_if_nonfinite=True,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.full_tensor() if hasattr(norm, "full_tensor") else norm


def sft_step(model, batches, optimizer, cfg, device, *, group=None):
    # Average over valid target tokens globally, including uneven completion
    # lengths. DDP/FSDP average gradients, so compensate for that division.
    tokens = torch.tensor(sum(int(b["labels"][:, 1:].ne(-100).sum()) for b in batches), device=device)
    width = dist.get_world_size(group)
    counting = dist.all_reduce(tokens, group=group, async_op=True) if width > 1 else None
    total = torch.zeros((), device=device)
    for i, batch in enumerate(batches):
        with accumulate(model, i == len(batches) - 1):
            loss = supervised_loss(model, batch, device, prefix_sharing=cfg.prefix_sharing)
            if i == 0:
                if counting is not None:
                    counting.wait()
                if not tokens.item():
                    raise ValueError("no target tokens in this update")
            (loss * (width / tokens)).backward()
            total += loss.detach()
            del loss
            progressed()
    reporting = dist.all_reduce(total, group=group, async_op=True) if width > 1 else None
    norm = _update(model, optimizer, cfg.clip)
    if reporting is not None:
        reporting.wait()
    return {"tokens": int(tokens.item()), "loss": (total / tokens).item(), "grad_norm": norm.item()}


@contextmanager
def reference_policy(base):
    """Use the initial policy if saved, or the adapter-free base."""
    if "reference" in base.peft_config:
        base.set_adapter("reference", inference_mode=True)
        try:
            yield
        finally:
            base.set_adapter("default")
    else:
        with base.disable_adapter():
            yield


def rl_step(
    model,
    base,
    tokenizer,
    batches,
    optimizer,
    cfg,
    device,
    *,
    group=None,
    measurement=None,
    retention=None,
):
    replicated = cfg.strategy in ("ddp", "diloco")
    branched = cfg.prefix_sharing and replicated
    if cfg.retain_rollout_weights and retention is None:
        retention = plan_retention(model, cfg.rollout_weight_budget_mib << 20)

    def forward(ids, mask):
        return _policy(model, ids, mask, keep=cfg.max_new_tokens + 1)

    def decode(ids, mask, cache):
        return decode_group(model, ids, mask, cache, cfg.generations)

    def score(rollout, tree):
        if tree is not None:
            return tree.logps(model, rollout)
        if branched:
            return model(grouped=rollout)
        return _completion_logps(
            forward,
            rollout.input_ids,
            rollout.attention_mask,
            rollout.prompt_length,
            rollout.temperature,
        )

    start = time.perf_counter()
    rollouts = []
    for b in batches:
        with retain_for_decode(model, retention) if cfg.retain_rollout_weights else nullcontext():
            rollout = make_rollout(
                forward,
                b["input_ids"].to(device),
                b["attention_mask"].to(device),
                b["answers"],
                tokenizer=tokenizer,
                num_generations=cfg.generations,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                decode_forward=decode,
                skip_finished=replicated and device.type == "cpu",
            )
        if measurement is not None:
            measurement.observe(rollout)
        # Preserve causal attention on accelerators and avoid a quadratic
        # mask for long prompts. FSDP keeps one forward per scoring call.
        use_cache = branched and (device.type == "cuda" or rollout.prompt_length >= 256)
        tree = pack_rollout(rollout) if cfg.prefix_sharing and not use_cache else None
        if cfg.beta:
            with torch.no_grad(), reference_policy(base):
                rollout.ref_logps = score(rollout, tree).masked_fill(~rollout.completion_mask, 0)
        rollouts.append((rollout, tree))
    synchronize(device)
    elapsed = time.perf_counter() - start
    stats = {}
    for _ in range(cfg.policy_updates):
        stats.clear()
        for i, (rollout, tree) in enumerate(rollouts):
            with accumulate(model, i == len(rollouts) - 1):
                loss, metrics = grpo_objective(
                    score(rollout, tree), rollout, beta=cfg.beta, clip_epsilon=cfg.clip_epsilon
                )
                (loss / len(rollouts)).backward()
                progressed()
                for k, v in metrics.items():
                    stats[k] = stats.get(k, 0) + v
        norm = _update(model, optimizer, cfg.clip)
    keys = (*POLICY_MEANS, "completion_tokens", "sequence_count")
    values = torch.stack([stats[k].float() for k in keys])
    width = dist.get_world_size(group)
    if width > 1:
        dist.all_reduce(values, group=group)
    values[:-2] /= len(rollouts) * width
    result = dict(zip(keys, values.tolist(), strict=True))
    result["tokens"] = int(result.pop("completion_tokens"))
    result["rollout_seconds"] = elapsed
    result["grad_norm"] = norm.item()
    return result


def _batch_groups(stream, cursor, plan):
    """Globally drop the same incomplete tail regardless of active world size."""
    size = len(stream.dataset)
    epoch, start = cursor["epoch"], cursor["position"]
    width = plan["global_batch"]
    if size < width:
        raise ValueError(f"dataset has {size} examples, smaller than global batch {width}")
    if not 0 <= start <= size or start % width:
        raise ValueError("checkpoint cursor is off the global batch boundary")
    while True:
        iterator = stream.batches(
            epoch=epoch,
            cursor=start,
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            drop_last=True,
        )
        try:
            while start + width <= size:
                group = [next(iterator) for _ in range(plan["accumulate"])]
                start += width
                if group[-1]["next_cursor"] != start:
                    raise RuntimeError("unexpected data cursor")
                yield group, {"epoch": epoch, "position": start}
        finally:
            iterator.close()
        epoch, start = epoch + 1, 0


def _rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _publish(base, adapter, root, step, ident, device):
    """Keep every watchdog alive only as rank zero finishes real export phases."""
    rank = dist.get_rank()
    status = torch.zeros(1, device=device, dtype=torch.uint8)
    pulse()
    if rank:
        while True:
            dist.broadcast(status, src=0)
            pulse()
            code = status.item()
            if code == 1:
                return None
            if code == 2:
                raise RuntimeError("rank zero failed to publish the adapter")

    last = time.monotonic()

    def notify(code=0):
        nonlocal last
        if code or time.monotonic() - last >= 1:
            dist.broadcast(status.fill_(code), src=0)
            pulse()
            last = time.monotonic()

    try:
        path = export(base, adapter, root, step, ident, progress=notify)
    except dist.DistError:
        raise
    except Exception:
        notify(2)
        raise
    notify(1)
    return path


def train(cfg: Train, plan: dict, device: torch.device, *, qualify=False):
    root = Path(cfg.output)
    rank, world = dist.get_rank(), dist.get_world_size()
    indexer = os.environ.get("HEMATRAIN_INDEXER") or shutil.which("hematrain")
    wait = min(180, cfg.timeout_seconds * 0.8) if plan["attempt"] else 0
    with (
        writer(root, device, wait_seconds=wait),
        JsonlDataset(cfg.data, cfg.shards, indexer=indexer) as dataset,
    ):
        pulse()
        base_id = base_identity(cfg)
        run_inputs = {
            "runtime": __version__,
            "config": cfg.identity(),
            "data": dataset.fingerprint,
            "base": base_id,
            "adapter": directory_digest(str(_export_root(Path(cfg.adapter)))) if cfg.adapter else None,
            "dependencies": {
                name: version(name)
                for name in ("torch", "peft", "transformers", "tokenizers", "accelerate")
            },
            "torch_build": str(torch.__version__),
            "global_batch": plan["global_batch"],
        }
        ident = fingerprint_run(run_inputs)
        agreement(ident, device, "model, job, runtime or dataset")
        store = CheckpointStore(root / "checkpoints", run_fingerprint=ident, keep_last=cfg.keep_last)
        saved = store.load_latest_or_none()
        initial = saved["step"] if saved is not None else 0
        cursor = saved["data_cursor"] if saved is not None else {"epoch": 0, "position": 0}
        agreement(
            fingerprint_run({"step": initial, "cursor": cursor, "payload": store.loaded_digest}),
            device,
            "checkpoint",
        )
        if initial and cfg.benchmark_warmup:
            raise ValueError("benchmark requires a fresh output directory")
        if initial > cfg.steps:
            raise ValueError("requested fewer steps than already committed")
        pulse()
        base, tokenizer = load(cfg, base_id=base_id)
        pulse()
        groups = Replicas(plan, cfg.timeout_seconds) if cfg.strategy == "diloco" else None
        local = groups.local if groups else None
        model = wrap(base, cfg, device, plan, group=local)
        model.train(cfg.mode == "sft")
        retention = None
        if cfg.retain_rollout_weights:
            retention = plan_retention(model, cfg.rollout_weight_budget_mib << 20)
            agreement(
                fingerprint_run({"sizes": list(retention.sizes), "selected": list(retention.selected)}),
                device,
                "rollout weight plan",
            )
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        if saved is not None:
            restore(base, None if groups else optimizer, saved)
        outer = DiLoCo(base, optimizer, groups, cfg, saved) if groups else None
        if outer and initial % cfg.local_steps:
            raise ValueError("DiLoCo resume requires a completed synchronization window")
        if rank == 0 and outer and outer.reset_inner:
            emit(
                "warning",
                reason="replica_layout_changed",
                step=initial,
                advice="Restored outer momentum and reset replica-local AdamW state.",
            )
        rng_restore(saved["rng_states"] if saved else None, device, cfg.seed, initial)
        stream = BatchStream(
            dataset,
            tokenizer,
            mode=cfg.mode,
            max_length=cfg.max_length,
            batch_size=plan["micro_batch"],
            seed=cfg.seed,
            prefetch=cfg.prefetch,
        )
        if rank == 0:
            # Compared jobs must have identical content and optimization
            # settings. Execution choices stay in the stricter checkpoint ID.
            matched = {
                k: v
                for k, v in run_inputs["config"].items()
                if k not in {"prefix_sharing", "retain_rollout_weights", "rollout_weight_budget_mib"}
            }
            payload = {}
            if retention is not None:
                payload.update(
                    rollout_weight_budget_mib=cfg.rollout_weight_budget_mib,
                    retained_weight_bytes=retention.retained_bytes,
                    retained_units=len(retention.selected),
                    sharded_units=len(retention.units),
                )
            if cfg.gradient_compression in ("int8", "int12") and world == 2:
                from .quantized import logical_bytes

                payload["packed_gradient_bytes"] = logical_bytes(params, cfg.gradient_compression)
            emit(
                "ready",
                attempt=plan["attempt"],
                step=initial,
                cursor=cursor,
                world=world,
                mode=cfg.mode,
                strategy=cfg.strategy,
                prefix_sharing=cfg.prefix_sharing,
                retain_rollout_weights=cfg.retain_rollout_weights,
                gradient_compression=cfg.gradient_compression if world > 1 else "none",
                replicas=plan["replicas"] if cfg.strategy in ("hsdp", "diloco") else 1,
                replica_workers=plan["replica_workers"] if cfg.strategy in ("hsdp", "diloco") else world,
                global_batch=plan["global_batch"],
                fingerprint=ident,
                workload=fingerprint_run({**run_inputs, "config": matched}),
                indexer="blood" if indexer else "python",
                device=device.type,
                backend=dist.get_backend(),
                accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                dtype=cfg.dtype,
                runtime=__version__,
                trainable=sum(p.numel() for p in params),
                total=sum(p.numel() for p in model.parameters()),
                **payload,
            )
        if initial == cfg.steps and not qualify:
            path = _publish(base, saved["adapter_state"], root, initial, ident, device)
            if rank == 0:
                emit("done", step=initial, adapter=str(path), resumed=True)
            return
        informative = saved["training_state"].get("informative_groups", 0) if saved else 0
        del saved
        measurement = Measurement(cfg, device) if cfg.benchmark_warmup and not qualify else None
        iterator = _batch_groups(stream, cursor, plan)
        dist.barrier()
        pulse()
        start = time.perf_counter()
        total_tokens = 0
        commits = CheckpointWriter(
            store, background=cfg.async_checkpoint and rank == 0 and not qualify, initial=initial
        )
        try:
            width = cfg.local_steps
            end = initial + width if qualify else cfg.steps
            for step in range(initial + width, end + 1, width):
                before = time.perf_counter()
                data_seconds = 0.0
                updates = []
                for _ in range(width):
                    load_start = time.perf_counter()
                    batches, cursor = next(iterator)
                    data_seconds += time.perf_counter() - load_start
                    if cfg.mode == "sft":
                        updates.append(sft_step(model, batches, optimizer, cfg, device, group=local))
                    else:
                        updates.append(
                            rl_step(
                                model,
                                base,
                                tokenizer,
                                batches,
                                optimizer,
                                cfg,
                                device,
                                group=local,
                                measurement=measurement,
                                retention=retention,
                            )
                        )
                metrics = outer.synchronize(updates) if outer else updates[0]
                if cfg.mode == "grpo":
                    informative += round(
                        (1 - metrics["zero_std_group_fraction"]) * plan["global_batch"] * width
                    )
                    if rank == 0 and informative == 0 and step in (width, cfg.steps):
                        emit(
                            "warning",
                            step=step,
                            reason="no_reward_variation",
                            advice="Check the answer format and warm-start adapter. Every group tied.",
                        )
                total_tokens += metrics["tokens"]
                synchronize(device)
                trained = time.perf_counter()
                commit = step % cfg.checkpoint_every == 0 or step == end
                if commit:
                    if rank and cfg.strategy == "ddp":
                        # Replicated DDP saves one copy. RNG still belongs to each rank.
                        adapter, moments = None, None
                    else:
                        adapter, moments = snapshot(base, None if outer else optimizer)
                    if outer:
                        moments = outer.snapshot()
                    states = rng_snapshot(device)
                    if rank == 0 and not qualify:
                        commits.save(
                            final=step == end,
                            rank=0,
                            step=step,
                            data_cursor=cursor,
                            adapter_state=adapter,
                            optimizer_state=moments,
                            rng_states=states,
                            training_state={
                                "world": world,
                                "optimizer_steps": step * cfg.policy_updates,
                                "informative_groups": informative,
                            },
                        )
                    dist.barrier()
                    del states, moments
                pulse()
                if qualify:
                    break
                now = time.perf_counter()
                if rank == 0:
                    commits.poll()
                    record = dict(
                        step=step,
                        cursor=cursor,
                        attempt=plan["attempt"],
                        world=world,
                        committed=step == commits.durable_step,
                        durable_step=commits.durable_step,
                        checkpoint_requested=commit,
                        seconds=now - before,
                        elapsed=now - start,
                        data_seconds=data_seconds,
                        checkpoint_seconds=now - trained if commit else 0.0,
                        tokens_per_second=metrics["tokens"] / (now - before),
                        **metrics,
                    )
                    emit("step", **record)
                    append_metrics(root, record)
                if measurement is not None:
                    measurement.boundary(step)
                    if step == measurement.end:
                        measurement = None
                if commit and step != cfg.steps:
                    del adapter
        finally:
            try:
                commits.close()
            finally:
                iterator.close()
        dist.barrier()
        elapsed = time.perf_counter() - start
        peaks = torch.tensor(
            [_rss(), torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0],
            dtype=torch.int64,
            device=device,
        )
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        if qualify:
            if rank == 0:
                emit(
                    "qualified",
                    attempt=plan["attempt"],
                    world=world,
                    global_batch=plan["global_batch"],
                    accumulate=plan["accumulate"],
                    resumed_from=initial,
                    next_cursor=cursor,
                    device=device.type,
                    backend=dist.get_backend(),
                    strategy=cfg.strategy,
                    peak_rss_bytes=int(peaks[0]),
                    peak_cuda_bytes=int(peaks[1]),
                    seconds=elapsed,
                    loss=metrics["loss"],
                    grad_norm=metrics["grad_norm"],
                    tokens=total_tokens,
                    adapter_tensors=len(adapter),
                    weights_saved=False,
                    local_steps=width,
                )
            return
        path = _publish(base, adapter, root, cfg.steps, ident, device)
        if rank == 0:
            emit(
                "done",
                step=cfg.steps,
                resumed_from=initial,
                adapter=str(path),
                seconds=elapsed,
                tokens=total_tokens,
                tokens_per_second=total_tokens / elapsed,
                samples=(cfg.steps - initial) * plan["global_batch"],
                final_loss=metrics["loss"],
                peak_rss_bytes=int(peaks[0]),
                peak_cuda_bytes=int(peaks[1]),
            )

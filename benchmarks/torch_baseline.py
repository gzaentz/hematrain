"""Plain PyTorch DDP updates and optional CPU DeepSpeed ZeRO-2 reference."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )


def batch_groups(stream, *, rank, world, global_batch, micro_batch):
    """Read the same rank-local microbatches and drop the same global tail."""
    if global_batch < 1 or micro_batch < 1 or global_batch % (micro_batch * world):
        raise ValueError("global_batch must be a positive multiple of micro_batch * world")
    if len(stream.dataset) < global_batch:
        raise ValueError("dataset must contain at least one full global batch")
    accumulation = global_batch // (micro_batch * world)
    epoch = 0
    while True:
        batches = stream.batches(epoch=epoch, rank=rank, world_size=world, drop_last=True)
        try:
            for _ in range(len(stream.dataset) // global_batch):
                yield [next(batches) for _ in range(accumulation)]
        finally:
            batches.close()
        epoch += 1


def target_loss(model, batch, *, device="cpu"):
    """Project only positions whose next token contributes to SFT."""
    import torch.nn.functional as F

    from hematrain.model import SELECTIVE_MODELS

    targets = batch["labels"][:, 1:]
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    if model.module.config.model_type in SELECTIVE_MODELS:
        valid = targets.ne(-100)
        logits = model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
            logits_to_keep=F.pad(valid, (0, 1), value=False).to(device),
        ).logits
        labels = targets[valid]
    else:
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
        labels = targets
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1).to(device), reduction="sum"
    )


def update(model, optimizer, batches, params, clip, *, zero2=False):
    """One globally token-normalized update, with DDP synchronization on the last backward."""
    import torch
    import torch.distributed as dist

    device = params[0].device
    count = torch.tensor(sum(int(b["labels"][:, 1:].ne(-100).sum()) for b in batches), device=device)
    dist.all_reduce(count)
    if not count.item():
        raise ValueError("no target tokens in this update")
    loss_sum = torch.zeros((), device=device)
    if zero2:
        if len(batches) != 1:
            raise ValueError("ZeRO-2 benchmark requires one microbatch per rank")
        loss = target_loss(model, batches[0], device=device)
        model.backward(loss * (dist.get_world_size() / count))
        loss_sum += loss.detach()
        model.step()
    else:
        for i, batch in enumerate(batches):
            with model.no_sync() if i < len(batches) - 1 else nullcontext():
                loss = target_loss(model, batch, device=device)
                (loss * (dist.get_world_size() / count)).backward()
                loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    dist.all_reduce(loss_sum)
    return (loss_sum / count).item(), int(count.item())


def zero_engine(base, optimizer, cfg, cluster):
    import deepspeed
    from deepspeed.accelerator import get_accelerator

    if get_accelerator().device_name() != "cpu":
        raise ValueError("the ZeRO-2 baseline requires DS_ACCELERATOR=cpu")
    # A single 4 MiB bucket fits all 460,800 FP32 LoRA gradients. Larger
    # default buckets are intended for full-model training on accelerators.
    engine, *_ = deepspeed.initialize(
        model=base,
        optimizer=optimizer,
        dist_init_required=False,
        config={
            "train_batch_size": cluster["global_batch"],
            "train_micro_batch_size_per_gpu": cluster["micro_batch"],
            "gradient_accumulation_steps": 1,
            "gradient_clipping": cfg.clip,
            "communication_data_type": "fp32",
            "steps_per_print": 100000,
            "zero_optimization": {
                "stage": 2,
                "reduce_bucket_size": 1 << 20,
                "allgather_bucket_size": 1 << 20,
                "overlap_comm": False,
                "contiguous_gradients": True,
                "reduce_scatter": True,
            },
        },
    )
    if engine.zero_optimization_stage() != 2 or not engine.optimizer.partition_gradients:
        raise RuntimeError("DeepSpeed did not use ZeRO-2 gradient partitioning")
    return engine


def run_baseline(cfg, cluster, warmup, *, zero2=False, model_loader=None):
    """Measure optimizer updates only; initialization and warmup are excluded."""
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.model import load

    if (
        cfg.mode != "sft"
        or cfg.device != "cpu"
        or cfg.dtype != "float32"
        or cfg.strategy != "ddp"
        or cluster["workers"] * cluster.get("target_nodes", 1) != 2
        or dist.get_world_size() != 2
        or type(warmup) is not int
        or warmup < 0
        or cfg.steps < 1
    ):
        raise ValueError("reference requires two CPU DDP ranks and a valid SFT window")
    rank, world = dist.get_rank(), dist.get_world_size()
    global_batch, micro_batch = cluster["global_batch"], cluster["micro_batch"]
    if (
        type(global_batch) is not int
        or type(micro_batch) is not int
        or micro_batch < 1
        or global_batch < 1
        or global_batch % (micro_batch * world)
    ):
        raise ValueError("global_batch must be a positive multiple of micro_batch * world")

    base, tokenizer = (model_loader or load)(cfg)
    params = [p for p in base.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    if zero2:
        model = zero_engine(base, optimizer, cfg, cluster)
    elif cluster.get("target_nodes", 1) == 2:
        # Same tensor agreement and DDP options on both hosts, including
        # batched gradient copies. The optimizer and SFT loop stay independent.
        from hematrain.distributed import wrap

        model = wrap(base, cfg, torch.device("cpu"), {})
    else:
        model = DistributedDataParallel(base, forward_sync_buffers=False, gradient_as_bucket_view=True)
    model.train()
    torch.manual_seed(cfg.seed + rank)
    losses, warmup_losses, tokens = [], [], 0
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        stream = BatchStream(
            dataset,
            tokenizer,
            mode="sft",
            max_length=cfg.max_length,
            batch_size=micro_batch,
            seed=cfg.seed,
            prefetch=cfg.prefetch,
        )
        groups = batch_groups(
            stream, rank=rank, world=world, global_batch=global_batch, micro_batch=micro_batch
        )
        try:
            if warmup == 0:
                dist.barrier()
                started = time.perf_counter()
            for step in range(warmup + cfg.steps):
                loss, count = update(model, optimizer, next(groups), params, cfg.clip, zero2=zero2)
                if step < warmup:
                    warmup_losses.append(loss)
                    if step + 1 == warmup:
                        dist.barrier()
                        started = time.perf_counter()
                else:
                    losses.append(loss)
                    tokens += count
            dist.barrier()
            seconds = time.perf_counter() - started
        finally:
            groups.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss = int(rss if sys.platform == "darwin" else rss * 1024)
    samples = cfg.steps * global_batch
    result = {
        "rank": rank,
        "steps": cfg.steps,
        "warmup": warmup,
        "global_batch": global_batch,
        "samples": samples,
        "tokens": tokens,
        "seconds": seconds,
        "samples_per_second": samples / seconds,
        "tokens_per_second": tokens / seconds,
        "peak_rss_bytes": peak_rss,
        "peak_cuda_bytes": 0,
        "final_loss": losses[-1],
        "losses": losses,
        "warmup_losses": warmup_losses,
    }
    if zero2:
        result.update(
            zero_stage=int(model.zero_optimization_stage()),
            partitions=model.optimizer.partition_count,
            skipped_steps=model.skipped_steps,
            updates=model.global_steps,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--paired-worker", action="store_true", required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--listen-fd", type=int)
    parser.add_argument("--zero2", action="store_true")
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if (args.rank == 0) != (args.listen_fd is not None):
        parser.error("only rank zero requires the pre-bound socket")
    from hematrain.network import bind_fabric

    plan = {"nodes": [{"host": "local", "address": "127.0.0.1"}]}
    host = bind_fabric(plan, 0)
    os.environ.update(
        MASTER_ADDR=host,
        MASTER_PORT=str(args.port),
        WORLD_SIZE="2",
        RANK=str(args.rank),
        LOCAL_RANK=str(args.rank),
        LOCAL_WORLD_SIZE="2",
    )
    import torch
    import torch.distributed as dist

    from hematrain.config import Train

    torch.set_num_threads(1)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    cfg = Train.parse(job["train"])
    timeout = timedelta(seconds=cfg.timeout_seconds)
    store = dist.TCPStore(
        host, args.port, 2, args.rank == 0, timeout=timeout, master_listen_fd=args.listen_fd
    )
    dist.init_process_group("gloo", store=store, rank=args.rank, world_size=2, timeout=timeout)
    try:
        result = run_baseline(cfg, job["cluster"], args.warmup, zero2=args.zero2)
        args.report.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

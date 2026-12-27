"""Isolate SFT update time by alternating two independent learners on the same ranks.

The full-process comparison in benchmarks.compare includes input and trainer
overhead. This experiment uses pretokenized batches and one process group to
limit the effect of changing host load. Both arms use the same DDP options.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from hematrain import __version__
from hematrain.config import Train
from hematrain.network import bind_fabric

from . import banking
from .compare import paired_rates, validate_pair, write_new
from .pretrained import MODEL, REVISION, public_splits, read_model
from .torch_baseline import update


def summarize(rows, batch, warmup):
    counts, losses, seconds = zip(*rows, strict=True)
    if any(n != 2 * batch for n in counts) or any(t <= 0 for t in seconds):
        raise ValueError("unexpected crossover workload")
    elapsed = list(seconds[warmup:])
    total = sum(elapsed)
    tokens = sum(counts[warmup:])
    return dict(
        global_batch=batch,
        samples=len(elapsed) * batch,
        warmup=warmup,
        steps=len(elapsed),
        tokens=tokens,
        losses=list(losses[warmup:]),
        warmup_losses=list(losses[:warmup]),
        step_seconds=elapsed,
        seconds=total,
        tokens_per_second=tokens / total,
    )


def run(rank, cfg, batch, repeats, reference):
    import torch
    import torch.distributed as dist

    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.distributed import wrap
    from hematrain.model import load
    from hematrain.prefix import pack
    from hematrain.training import sft_step

    device = torch.device("cpu")
    arms = ("hematrain", reference)
    configs = {"hematrain": cfg, reference: replace(cfg, prefix_sharing=False)}
    models, params = {}, {}
    for arm in arms:
        base, tokenizer = load(configs[arm])
        params[arm] = [p for p in base.parameters() if p.requires_grad]
        models[arm] = wrap(base, configs[arm], device, {}).train()
    initial = [p.detach().clone() for p in params[reference]]
    if not all(torch.equal(p, q) for p, q in zip(params["hematrain"], initial, strict=True)):
        raise RuntimeError("different initial adapters")
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        stream = BatchStream(
            dataset,
            tokenizer,
            mode="sft",
            max_length=cfg.max_length,
            batch_size=batch // 2,
            seed=cfg.seed,
            prefetch=0,
        )
        batches = list(stream.batches(epoch=0, rank=rank, world_size=2, drop_last=True))
    warmup = 32 // batch
    if len(batches) != 192 // batch:
        raise RuntimeError("expected one complete training epoch")
    # Count actual forward input positions, including padding in ordinary rows.
    sizes = torch.zeros(3, dtype=torch.int64)
    for b in batches[warmup:]:
        ids = b["input_ids"]
        tree = pack(ids, b["attention_mask"], b["labels"][:, 1:].ne(-100), device)
        sizes[0] += ids.numel()
        sizes[1] += tree.input_ids.numel() if tree is not None else ids.numel()
        sizes[2] += int(tree is not None)
    dist.all_reduce(sizes)
    data = {arm: [] for arm in arms}
    for trial in range(repeats):
        with torch.no_grad():
            for arm in arms:
                for p, start in zip(params[arm], initial, strict=True):
                    p.copy_(start)
        optim = {k: torch.optim.AdamW(v, lr=cfg.lr, weight_decay=0.0) for k, v in params.items()}
        rows = {arm: [] for arm in arms}
        for step, b in enumerate(batches):
            for arm in arms if (trial + step) % 2 == 0 else arms[::-1]:
                dist.barrier()
                start_time = time.perf_counter()
                if arm != "torch":
                    stats = sft_step(models[arm], [b], optim[arm], configs[arm], device)
                    loss, tokens = stats["loss"], stats["tokens"]
                else:
                    loss, tokens = update(models[arm], optim[arm], [b], params[arm], cfg.clip)
                duration = torch.tensor(time.perf_counter() - start_time, dtype=torch.float64)
                dist.all_reduce(duration, op=dist.ReduceOp.MAX)
                rows[arm].append((tokens, loss, duration.item()))
        for arm in arms:
            data[arm].append(summarize(rows[arm], batch, warmup))
        validate_pair(data["hematrain"][-1], data[reference][-1], trial + 1, baseline=reference)
        if rank == 0:
            print(f"Verified epoch {trial + 1} of {repeats}", flush=True)
    return {
        "runs": data,
        "paired": paired_rates(data, reference),
        "positions": dict(zip(("rows", "shared", "packed_batches"), sizes.tolist(), strict=True)),
    }


def worker(rank, root, args):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        cfg = Train(
            data=str(root),
            output=str(root),
            steps=192 // args.batch,
            model=str(args.model),
            lr=0.0005,
            max_length=96,
            prefix_sharing=True,
        )
        result = run(rank, cfg, args.batch, args.repeats, args.reference)
        if rank == 0:
            result["environment"] = dict(
                model=MODEL,
                revision=REVISION,
                seed=cfg.seed,
                runtime=__version__,
                platform=platform.platform(),
                torch=str(torch.__version__),
                threads=1,
                workers=2,
                device="cpu",
                global_batch=args.batch,
                dataset=dict(
                    name="PolyAI/BANKING77",
                    revision=banking.REVISION,
                    rows=192,
                    sha256=hashlib.sha256((root / "train.jsonl").read_bytes()).hexdigest(),
                ),
            )
            write_new(root / "output.json", result)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--banking77", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--batch", type=int, choices=(4, 8), default=4)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument(
        "--reference",
        choices=("torch", "standard"),
        default="torch",
        help="compare to PyTorch or to the same RC2 update with prefix sharing disabled",
    )
    args = p.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        p.error("an even number of repeats is required")
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("use a new report name in an existing directory")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    read_model(args.model)
    from torch.multiprocessing import spawn

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with (root / "train.jsonl").open("w") as stream:
            for item in public_splits(args.banking77)[0]:
                print(json.dumps(item), file=stream)
        spawn(worker, args=(root, args), nprocs=2)
        data = json.loads((root / "output.json").read_text())
        write_new(args.report, data)
        print(data["paired"])


if __name__ == "__main__":
    main()

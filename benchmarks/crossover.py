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
from importlib.metadata import version
from pathlib import Path

import hematrain
from hematrain import __version__
from hematrain.config import Train
from hematrain.network import bind_fabric, check_address

from . import banking
from .compare import paired_rates, validate_pair, write_new
from .pretrained import MODEL, REVISION, public_splits, read_model
from .torch_baseline import update


def peer_plan(peers, rank, port):
    if peers is None and rank is None and port is None:
        return None
    if (
        not peers
        or len(peers) != 2
        or len(set(peers)) != 2
        or rank not in (0, 1)
        or not port
        or not 1024 <= port <= 65535
    ):
        raise ValueError("provide two distinct private addresses, a rank and a port in 1024..65535")
    return {
        "nodes": [{"address": check_address(ip, single=False)} for ip in peers],
        "port": port,
        "workers": 1,
        "world": 2,
    }


def linux_boot_digest():
    """Two interfaces can share a kernel. Compare boot IDs without logging the IDs."""
    if platform.system() != "Linux":
        raise ValueError("the two-host crossover requires Linux on both peers")
    return hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).digest()


def check_peer_digests(values):
    if (
        len(values) != 2
        or values[0] == values[1]
        or any(len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in values)
    ):
        raise ValueError("the crossover requires two distinct Linux boot IDs")


def summarize(rows, batch, warmup, *, expected=None):
    counts, losses, seconds = zip(*rows, strict=True)
    targets = tuple(expected) if expected is not None else (2 * batch,) * len(counts)
    if counts != targets or min(counts) < 1 or any(t <= 0 for t in seconds):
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


def check_device(device, dtype, plan):
    if device == "cuda" and not plan:
        raise ValueError("CUDA crossover requires two Linux peers with --peers, --rank and --port")
    if device == "cpu" and dtype != "float32":
        raise ValueError("bfloat16 requires CUDA")


def worker_source_digest(package):
    """Compare installed code even for two editable installs with one version."""
    modules = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package.glob("*.py")}
    if not {"training.py", "distributed.py", "prefix.py"} <= modules.keys():
        raise ValueError("the crossover requires installed HemaTrain Python sources")
    return hashlib.sha256(json.dumps(modules, sort_keys=True).encode()).hexdigest()


def accelerator_info(device):
    """Require identical hardware and math settings across the paired ranks."""
    if device.type == "cpu":
        return None
    import torch

    props = torch.cuda.get_device_properties(device)
    return dict(
        name=props.name,
        compute_capability=[props.major, props.minor],
        total_bytes=props.total_memory,
        cuda=torch.version.cuda,
        nccl=list(torch.cuda.nccl.version()),
        requested_network=os.environ.get("NCCL_NET", "automatic"),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
    )


def run(rank, cfg, batch, repeats, reference, device):
    import torch
    import torch.distributed as dist

    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.distributed import synchronize, wrap
    from hematrain.model import load
    from hematrain.prefix import pack
    from hematrain.training import sft_step

    arms = ("hematrain", reference)
    configs = {"hematrain": cfg, reference: replace(cfg, prefix_sharing=False)}
    models, params = {}, {}
    for arm in arms:
        base, tokenizer = load(configs[arm])
        models[arm] = wrap(base, configs[arm], device, {}).train()
        params[arm] = [p for p in models[arm].parameters() if p.requires_grad]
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
    sizes = torch.zeros(3, dtype=torch.int64, device=device)
    for b in batches[warmup:]:
        ids = b["input_ids"]
        tree = pack(ids, b["attention_mask"], b["labels"][:, 1:].ne(-100), device)
        sizes[0] += ids.numel()
        sizes[1] += tree.input_ids.numel() if tree is not None else ids.numel()
        sizes[2] += int(tree is not None)
    dist.all_reduce(sizes)
    data = {arm: [] for arm in arms}
    adapter_checks = []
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
                # Bound both arms by host time through completion of device work.
                synchronize(device)
                start_time = time.perf_counter()
                if arm != "torch":
                    stats = sft_step(models[arm], [b], optim[arm], configs[arm], device)
                    loss, tokens = stats["loss"], stats["tokens"]
                else:
                    loss, tokens = update(models[arm], optim[arm], [b], params[arm], cfg.clip)
                synchronize(device)
                duration = torch.tensor(
                    time.perf_counter() - start_time, dtype=torch.float64, device=device
                )
                dist.all_reduce(duration, op=dist.ReduceOp.MAX)
                rows[arm].append((tokens, loss, duration.item()))
        for arm in arms:
            data[arm].append(summarize(rows[arm], batch, warmup))
        validate_pair(data["hematrain"][-1], data[reference][-1], trial + 1, baseline=reference)
        with torch.no_grad():
            actual, expected = (torch.cat([p.flatten() for p in params[k]]) for k in arms)
            difference = actual - expected
            relative = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(expected)
            if not (relative <= 1e-3):
                raise RuntimeError("crossover final adapters disagree")
            adapter_checks.append(
                dict(
                    elements=actual.numel(),
                    max_abs=difference.abs().max().item(),
                    relative_l2=relative.item(),
                )
            )
        if rank == 0:
            print(f"Verified epoch {trial + 1} of {repeats}", flush=True)
    return {
        "runs": data,
        "paired": paired_rates(data, reference),
        "positions": dict(zip(("rows", "shared", "packed_batches"), sizes.tolist(), strict=True)),
        "adapter_checks": adapter_checks,
    }


def worker(rank, root, args):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    cfg = Train(
        data=str(root),
        output=str(root),
        steps=192 // args.batch,
        model=str(args.model),
        lr=0.0005,
        max_length=96,
        prefix_sharing=True,
        timeout_seconds=180,
        device=args.device,
        dtype=args.dtype,
    )
    if args.plan:
        from hematrain.distributed import connect

        device = connect(cfg, args.plan, rank, 0)
    else:
        device = torch.device("cpu")
        bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
        dist.init_process_group(
            "gloo",
            init_method=(root / "store").as_uri(),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=cfg.timeout_seconds),
        )
    try:
        from hematrain.checkpoint import fingerprint_run
        from hematrain.distributed import agreement, gather

        accelerator = accelerator_info(device)
        boots = []
        if args.plan:
            local = torch.tensor(list(linux_boot_digest()), dtype=torch.uint8, device=device)
            boots = [bytes(t.tolist()).hex() for t in gather(local)]
            check_peer_digests(boots)
        split = hashlib.sha256((root / "train.jsonl").read_bytes()).hexdigest()
        versions = {k: version(k) for k in ("torch", "transformers", "peft", "tokenizers")}
        worker_digest = worker_source_digest(Path(hematrain.__file__).parent)
        signature = fingerprint_run(
            {
                "batch": args.batch,
                "device": cfg.device,
                "dtype": cfg.dtype,
                "accelerator": accelerator,
                "repeats": args.repeats,
                "reference": args.reference,
                "versions": versions,
                "data": split,
                "runtime": __version__,
                "platform": platform.platform(),
                "worker": worker_digest,
                "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reference_source": hashlib.sha256(
                    Path(__file__).with_name("torch_baseline.py").read_bytes()
                ).hexdigest(),
            }
        )
        agreement(signature, device, "crossover versions, input and settings")
        result = run(rank, cfg, args.batch, args.repeats, args.reference, device)
        agreement(fingerprint_run(result), device, "crossover times, losses and final adapters")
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
                hosts=2 if args.plan else 1,
                boot_digests=boots,
                backend=dist.get_backend(),
                versions=versions,
                device=cfg.device,
                dtype=cfg.dtype,
                accelerator=accelerator,
                settings_sha256=signature,
                worker_source_sha256=worker_digest,
                global_batch=args.batch,
                dataset=dict(
                    name="PolyAI/BANKING77",
                    revision=banking.REVISION,
                    rows=192,
                    sha256=split,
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
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument(
        "--peers", nargs=2, metavar=("IP0", "IP1"), help="private IPv4 address per Linux host"
    )
    p.add_argument("--rank", type=int, choices=(0, 1), help="this host's index in --peers")
    p.add_argument("--port", type=int, help="private rendezvous port for --peers")
    p.add_argument(
        "--reference",
        choices=("torch", "standard"),
        default="torch",
        help="compare to PyTorch or to the same RC2 update with prefix sharing disabled",
    )
    args = p.parse_args()
    try:
        args.plan = peer_plan(args.peers, args.rank, args.port)
        check_device(args.device, args.dtype, args.plan)
    except ValueError as exc:
        p.error(str(exc))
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
        if args.plan:
            worker(args.rank, root, args)
            if args.rank:
                return
        else:
            spawn(worker, args=(root, args), nprocs=2)
        data = json.loads((root / "output.json").read_text())
        write_new(args.report, data)
        print(data["paired"])


if __name__ == "__main__":
    main()

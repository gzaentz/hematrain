"""Alternate matched Qwen3 updates on each batch and check both original exports."""

import argparse
import json
import math
import os
import re
import tempfile
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from statistics import median

from hematrain.config import Train
from hematrain.network import bind_fabric

from . import format_shift as study
from .compare import paired_rates, validate_pair, write_new
from .crossover import summarize

ARMS = study.ARMS
COUNT = study.WARMUP + study.STEPS
REPEATS = 6


def verify(data, archived):
    """Recompute both wall and process-time ratios. Never substitute one for the other."""
    study.verify(archived, data["layout"])
    runs = data["runs"]
    expected = data["targets"]
    if not (
        data["data_sha256"] == archived["data_sha256"]
        and len(expected) == COUNT
        and all(isinstance(n, int) and n > 0 for n in expected)
        and sum(expected[study.WARMUP :]) == archived["positions"]["tokens"]
        and all(len(runs[arm]) == REPEATS for arm in ARMS)
    ):
        raise ValueError("unexpected Qwen crossover workload")
    cpu, steps = [], []
    for index, (a, b) in enumerate(zip(*(runs[arm] for arm in ARMS), strict=True)):
        validate_pair(a, b, index + 1, baseline="standard")
        for arm, r in zip(ARMS, (a, b), strict=True):
            validate_pair(r, archived["trial"]["runs"][arm][0], index + 1, baseline="standard")
            wall = r["step_seconds"]
            if not (
                r["matched_export"] == archived["grades"][arm]["hashes"][0]
                and len(wall) == len(r["process_seconds"]) == study.STEPS
                and all(0 < v < math.inf for v in wall + r["process_seconds"])
                and r["seconds"] == sum(wall)
                and r["tokens_per_second"] == r["tokens"] / r["seconds"]
            ):
                raise ValueError("inconsistent Qwen crossover timing or export")
        cpu.append(sum(b["process_seconds"]) / sum(a["process_seconds"]))
        steps.extend(y / x for x, y in zip(a["step_seconds"], b["step_seconds"], strict=True))
    if data["paired"] != paired_rates(runs, "standard"):
        raise ValueError("rejected Qwen crossover ratios")
    return dict(
        **data["paired"],
        step_ratio=median(steps),
        step_wins=sum(v > 1 for v in steps),
        process_ratio=median(cpu),
        process_wins=sum(v > 1 for v in cpu),
    )


def check_export(base, folder, archived, arm):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    trial_id = archived["trial"]["id"]
    if not re.fullmatch(r"[0-9a-f]{12}", trial_id):
        raise ValueError("invalid trial identifier")
    path = (
        folder
        / f"run-bench-{trial_id}-0-{arm}"
        / f"adapter-{COUNT + 1:012d}"
        / "adapter_model.safetensors"
    )
    digest = study.digest(path)
    if digest != archived["grades"][arm]["hashes"][0]:
        raise ValueError("wrong graded adapter")
    reference = load_file(path)
    actual = get_peft_model_state_dict(base, save_embedding_layers=False)
    if reference.keys() != actual.keys() or any(
        not torch.equal(t, actual[k]) for k, t in reference.items()
    ):
        raise ValueError("alternating updates did not reproduce the graded adapter")
    return digest


def run(rank, folder, snapshot, archived):
    import torch
    import torch.distributed as dist

    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.distributed import gather, wrap
    from hematrain.model import load
    from hematrain.training import sft_step

    device = torch.device("cpu")
    cfg = Train(
        data=str(folder / "sft"),
        output=str(folder),
        steps=COUNT + 1,
        model=str(snapshot),
        max_length=study.LENGTH,
        seed=42,
        lr=0.0001,
        prefix_sharing=True,
    )
    base, tokenizer = load(cfg)
    model = wrap(base, cfg, device, {}).train()
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    configs = {arm: replace(cfg, prefix_sharing=arm == "hematrain") for arm in ARMS}
    with JsonlDataset(cfg.data, cfg.shards) as ds:
        stream = BatchStream(
            ds,
            tokenizer,
            mode="sft",
            max_length=cfg.max_length,
            batch_size=study.BATCH // 2,
            seed=cfg.seed,
            prefetch=0,
        )
        batches = list(stream.batches(epoch=0, rank=rank, world_size=2, drop_last=True))[: COUNT + 1]
    expected = torch.tensor([int(b["labels"][:, 1:].ne(-100).sum()) for b in batches[:COUNT]])
    dist.all_reduce(expected)
    targets = expected.tolist()
    runs = {arm: [] for arm in ARMS}
    for trial in range(REPEATS):
        # One immutable backbone per rank. Each arm owns its own LoRA weights
        # and AdamW moments. Restoring LoRA tensors stays outside the timer.
        saved = {arm: [p.clone() for p in initial] for arm in ARMS}
        opt = {arm: torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0) for arm in ARMS}
        rows = {arm: [] for arm in ARMS}
        cpu = {arm: [] for arm in ARMS}
        for i, batch in enumerate(batches):
            for arm in ARMS if (trial + i) % 2 == 0 else ARMS[::-1]:
                if any(p.grad is not None for p in params):
                    raise RuntimeError("gradient would be shared across learners")
                with torch.no_grad():
                    for p, src in zip(params, saved[arm], strict=True):
                        p.copy_(src)
                dist.barrier()
                consumed = time.process_time()
                start = time.perf_counter()
                stats = sft_step(model, [batch], opt[arm], configs[arm], device)
                wall = time.perf_counter() - start
                consumed = time.process_time() - consumed
                if i == COUNT:
                    result = summarize(rows[arm], study.BATCH, study.WARMUP, expected=targets)
                    result.update(
                        process_seconds=cpu[arm][study.WARMUP :],
                        matched_export=check_export(base, folder, archived, arm),
                    )
                    runs[arm].append(result)
                    continue
                with torch.no_grad():
                    for dest, p in zip(saved[arm], params, strict=True):
                        dest.copy_(p)
                times = torch.tensor([wall, consumed], dtype=torch.float64)
                both = torch.stack(gather(times))
                rows[arm].append((stats["tokens"], stats["loss"], both[:, 0].max().item()))
                cpu[arm].append(both[:, 1].sum().item())
        if rank == 0:
            print(f"Verified both ninth-step adapters for pair {trial + 1} of {REPEATS}", flush=True)
    return dict(
        layout=archived["layout"],
        data_sha256=archived["data_sha256"],
        targets=targets,
        runs=runs,
        paired=paired_rates(runs, "standard"),
    )


def worker(rank, root, folder, snapshot, archived):
    import torch
    import torch.distributed as dist

    from hematrain.checkpoint import fingerprint_run
    from hematrain.distributed import agreement

    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=10),
    )
    try:
        record = run(rank, folder, snapshot, archived)
        agreement(fingerprint_run(record), torch.device("cpu"), "step measurements")
        if rank == 0:
            print(verify(record, archived), flush=True)
            write_new(root / "result.json", record)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--study",
        type=Path,
        required=True,
        help="existing benchmarks.format_shift output, including adapters",
    )
    p.add_argument("--layout", choices=("instruction", "query"), required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("use a fresh report path")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    archived = json.loads((args.study / ("qwen-" + args.layout + ".json")).read_bytes())
    study.verify(archived, args.layout)
    if study.digest(args.study / "sft" / "train.jsonl") != archived["data_sha256"] or any(
        study.digest(args.model / k) != v for k, v in study.DIGESTS.items()
    ):
        raise ValueError("staged inputs differ from original format study")
    from torch.multiprocessing import spawn

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spawn(worker, args=(root, args.study, args.model, archived), nprocs=2)
        write_new(args.report, json.loads((root / "result.json").read_bytes()))


if __name__ == "__main__":
    main()

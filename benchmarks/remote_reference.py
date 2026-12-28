"""Compare full SFT loops on the same two Blood-selected Linux hosts."""

from __future__ import annotations

import json
import math
import os
import tempfile
import uuid
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from hematrain import __version__
from hematrain.config import Train, decode

from . import banking, peer_launch
from .compare import aggregate_ranks, launch_native, medians, paired_rates, validate_pair
from .fleet import measured
from .pretrained import pinned_workload

BASELINES = {"ddp": "torch", "trl": "trl", "trl-shared": "trl-shared", "deepspeed": "deepspeed"}
DEPENDENCIES = ("torch", "peft", "transformers", "tokenizers", "accelerate")
PINS = {"deepspeed": "0.20.4", "trl": "1.20.0", "datasets": "5.2.0"}


def dependencies(reference):
    packages = []
    if reference.startswith("trl"):
        packages = ["trl", "datasets"]
    if reference == "deepspeed":
        packages = ["deepspeed"]
    versions = {k: version(k) for k in (*DEPENDENCIES, *packages)}
    for package in packages:
        if versions[package] != PINS[package]:
            raise ValueError(f"expected {package}=={PINS[package]}")
    return versions


def run(rank, cfg, batch, reference):
    """One fresh reference process per host and trial. Collect both raw reports."""
    import torch

    def load_agreed(config):
        from hematrain.distributed import agreement, replica_digest
        from hematrain.model import load

        model, tokenizer = load(config)
        agreement(replica_digest(model), torch.device("cpu"), "reference model tensors")
        return model, tokenizer

    name = BASELINES[reference]
    cluster = dict(workers=1, target_nodes=2, global_batch=batch, micro_batch=batch // 2)
    cfg = replace(cfg, steps=160 // batch, prefix_sharing=False)
    warmup = 32 // batch
    if name.startswith("trl"):
        from .trl_baseline import run_baseline

        row = run_baseline(
            cfg, cluster, warmup, model_loader=load_agreed, paired=True, shared_loss=name == "trl-shared"
        )
        row["rank"] = rank
    else:
        from .torch_baseline import run_baseline

        zero = name == "deepspeed"
        row = run_baseline(cfg, cluster, warmup, zero2=zero, model_loader=load_agreed if zero else None)
    if torch.get_num_threads() != 1:
        raise RuntimeError("reference thread count changed")
    return {"ranks": gather_rows(row)}


def gather_rows(row):
    import torch

    from hematrain.distributed import gather

    # Use bounded JSON for inter-host metadata, never object collectives.
    raw = json.dumps(row, allow_nan=False).encode()
    if len(raw) > 16384:
        raise ValueError("oversize rank report")
    frame = torch.tensor(list(raw.ljust(16384)), dtype=torch.uint8)
    return [decode(bytes(t.tolist()).decode()) for t in gather(frame)]


def native_job(source, model, batch, suffix):
    """Take paths and placement from the job, other settings from the benchmark."""
    cfg = Train.parse(source["train"])
    output = Path(cfg.output)
    if not output.is_absolute() or not output.name or not Path(cfg.data).is_absolute():
        raise ValueError("provide absolute training data and shared output paths")
    count = 192 // batch + 1
    cluster = dict(source["cluster"], retries=0, min_nodes=2, global_batch=batch, micro_batch=batch // 2)
    train = dict(
        data=cfg.data,
        model=str(model),
        output=str(output.with_name(f"{output.name}-bench-{suffix}")),
        steps=count,
        benchmark_warmup=32 // batch,
        checkpoint_every=count,
        timeout_seconds=cfg.timeout_seconds,
        max_length=96,
        lr=0.0005,
        prefix_sharing=True,
    )
    return dict(cluster=cluster, train=train)


def workload(env):
    batch = env["global_batch"]
    cfg = Train(
        data="sft", output="out", steps=1, benchmark_warmup=32 // batch, max_length=96, lr=0.0005
    )
    runtime = dict(torch=env["torch"], dependencies={k: env["versions"][k] for k in DEPENDENCIES})
    return pinned_workload(cfg, runtime, banking.SFT_SHA256, release=__version__, batch=batch)


def checked_result(ranks, baseline, batch):
    result = aggregate_ranks(ranks, baseline)
    for row in ranks:
        if not (
            row["global_batch"] == batch
            and row["samples"] == 160
            and row["tokens"] == 320
            and row["steps"] == len(row["losses"]) == 160 // batch
            and row["warmup"] == len(row["warmup_losses"]) == 32 // batch
            and row["final_loss"] == row["losses"][-1]
            and row["peak_rss_bytes"] > 0
            and row["peak_cuda_bytes"] == 0
            and 0 < row["seconds"] < math.inf
            and row["samples_per_second"] == row["samples"] / row["seconds"]
            and row["tokens_per_second"] == row["tokens"] / row["seconds"]
        ):
            raise ValueError("unexpected rank timing, workload or loss")
    return result


def launch(args, plan, digests):
    from .crossover import verify_environment

    name = BASELINES[args.reference]
    batch = args.batch
    source = decode(args.cluster.read_text())
    # Freeze the published first placement for every arm. No spares or retries.
    source["cluster"].update(nodes=plan["nodes"], target_nodes=2, workers=1, port=plan["port"])
    commands = peer_launch.commands(args, plan, digests)
    runs = {"hematrain": [], name: []}
    environment = None
    raw = []
    trial_id = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        spec = Path(temp) / "job.json"
        for i in range(args.repeats):
            for arm in [name, "hematrain"] if i % 2 else ["hematrain", name]:
                if arm == "hematrain":
                    job = native_job(source, args.model, batch, f"{trial_id}-{i}")
                    spec.write_text(json.dumps(job))
                    events = launch_native(
                        [args.launcher, "run", spec], env=os.environ.copy(), timeout=args.timeout
                    )
                    native, worker = measured(events, job, 32 // batch, 160 // batch)
                    if not native.get("boot_digests"):
                        raise ValueError("full-loop runs need the guest_boot wrapper in docs/vm-lab.md")
                    threads = [e.get("threads") for e in events if e["event"] == "guest_boot"]
                    if threads != [1, 1]:
                        raise ValueError("expected one CPU thread per guest for both arms")
                    hashes = [e.get("source") for e in events if e["event"] == "guest_boot"]
                    if hashes != [digests[0]] * 2:
                        raise ValueError("native worker sources differ from the controller")
                    native["sources"] = hashes
                    native["threads"] = threads
                    native["worker"] = worker
                    runs[arm].append(native)
                else:
                    pair = peer_launch.collect(commands, args.timeout)
                    env = pair["environment"]
                    verify_environment(
                        env, batch, "cpu", "float32", digests, args.reference, args.repeats
                    )
                    if environment is not None and environment != env:
                        raise ValueError("remote reference runtime or host changed")
                    environment = env
                    raw.append(pair["ranks"])
                    runs[arm].append(checked_result(raw[-1], name, batch))
            if worker["workload"] != workload(environment):
                raise ValueError("expected the pinned model, split and dependencies on both sides")
            if native["boot_digests"] != sorted(environment["boot_digests"]):
                raise ValueError("native and reference boot IDs differ")
            validate_pair(
                native,
                runs[name][-1],
                i + 1,
                args.diagnostic,
                baseline=name,
                workload=environment["dataset"],
                environment=environment,
            )
            print(f"Verified pair {i + 1} of {args.repeats}", flush=True)
    return dict(
        environment=environment,
        runs=runs,
        ranks=raw,
        median=medians(runs),
        paired=paired_rates(runs, name),
    )

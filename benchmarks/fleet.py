"""Compare one optimization or two fleet sizes with the real launcher."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

from hematrain.config import Train, decode

from .compare import launch_native, native_window, paired_rates, validate_pair, write_new

SWITCHES = ("prefix_sharing", "retain_rollout_weights", "scale_out", "full_retention")


def variant(source, switch, enabled, steps, suffix):
    """Reserve a fresh sibling of the production path for each finite trial."""
    job = deepcopy(source)
    cfg = Train.parse(job["train"])
    if switch not in SWITCHES or cfg.strategy == "diloco":
        raise ValueError("select one optimization on DDP, FSDP or HSDP")
    output = Path(cfg.output)
    if not output.name or output.name in (".", ".."):
        raise ValueError("expected an output directory name")
    cluster = job["cluster"]
    cluster["retries"] = 0
    if switch == "scale_out":
        # Keep the global batch, rank-local microbatch and optimizer fixed.
        # Blood derives accumulation independently for each placement.
        small, large = cluster["min_nodes"], cluster["target_nodes"]
        unit = cluster["micro_batch"] * cluster["workers"]
        if (
            cfg.mode != "sft"
            or cfg.strategy != "ddp"
            or cfg.gradient_compression != "none"
            or not 1 <= small < large <= len(cluster["nodes"])
            or unit < 1
            or any(cluster["global_batch"] % (n * unit) for n in (small, large))
        ):
            raise ValueError(
                "scale_out needs uncompressed DDP SFT with distinct minimum and target "
                "host counts that both divide the batch exactly"
            )
        cluster["target_nodes"] = large if enabled else small
    elif switch == "full_retention":
        if not cfg.retain_rollout_weights or not cfg.rollout_weight_budget_mib:
            raise ValueError("full_retention needs a positive rollout_weight_budget_mib")
        if enabled:
            job["train"]["rollout_weight_budget_mib"] = 0
    else:
        job["train"][switch] = enabled
        if switch == "retain_rollout_weights" and not enabled:
            job["train"].pop("rollout_weight_budget_mib", None)
    job["train"].update(
        {
            "steps": steps,
            "checkpoint_every": steps,
            "output": str(output.with_name(f"{output.name}-bench-{suffix}")),
        }
    )
    Train.parse(job["train"])
    return job


def measured(events, job, warmup, steps):
    record = native_window(events, job=job, warmup=warmup, steps=steps)
    ready = next(e for e in events if e["event"] == "ready")
    # The disposable guest wrapper records the kernel on the same stdout
    # stream as this specific launch, independently of the host's count log.
    boots = sorted(e["digest"] for e in events if e["event"] == "guest_boot")
    if boots:
        if len(boots) != job["cluster"]["target_nodes"] or len(set(boots)) != len(boots):
            raise RuntimeError("expected one distinct kernel witness per guest")
        record["boot_digests"] = boots
    for key in ("prefix_sharing", "retain_rollout_weights"):
        record[key] = ready[key]
    if ready["retain_rollout_weights"]:
        for key in (
            "rollout_weight_budget_mib",
            "retained_weight_bytes",
            "retained_units",
            "sharded_units",
        ):
            record[key] = ready[key]
        budget = record["rollout_weight_budget_mib"] << 20
        if (
            not 0 < record["retained_units"] <= record["sharded_units"]
            or record["retained_weight_bytes"] <= 0
            or (budget and record["retained_weight_bytes"] > budget)
        ):
            raise RuntimeError("invalid rollout weight plan")
    return record, record.pop("worker")


def launch_ratios(data):
    """Within-pair wall ratios, including worker creation, warmup, saving and exit."""
    return [
        b["launch_seconds"] / a["launch_seconds"]
        for a, b in zip(data["hematrain"], data["standard"], strict=True)
    ]


def race(source, switch, warmup, steps, repeats, execute, *, diagnostic=None, on_pair=None):
    if min(warmup, steps, repeats) < 1 or repeats % 2:
        raise ValueError("use positive windows and an even number of pairs to balance launch order")
    identifier = uuid.uuid4().hex[:12]
    count = warmup + steps + 1
    trial_job = variant(source, switch, True, count, f"{identifier}-probe")
    trial_job["train"]["benchmark_warmup"] = warmup
    execute("probe", trial_job)
    data = {"hematrain": [], "standard": []}
    signature = None
    for trial in range(repeats):
        for enabled in (True, False) if trial % 2 == 0 else (False, True):
            arm = "hematrain" if enabled else "standard"
            job = variant(source, switch, enabled, count, f"{identifier}-{trial}-{arm}")
            job["train"]["benchmark_warmup"] = warmup
            start = perf_counter()
            events = execute("run", job)
            wall = perf_counter() - start
            record, current = measured(events, job, warmup, steps)
            record["launch_seconds"] = wall
            if switch == "scale_out":
                # native_window already verified world against this placement.
                record["world"] = current.pop("world")
                record["accumulate"] = current["global_batch"] // (
                    job["cluster"]["micro_batch"] * record["world"]
                )
            if signature is None:
                signature = current
            elif current != signature:
                raise RuntimeError("fleet, runtime, data or model changed between runs")
            data[arm].append(record)
        if switch == "full_retention":
            full, limited = data["hematrain"][-1], data["standard"][-1]
            if not (
                full["sharded_units"] == limited["sharded_units"]
                and full["retained_units"] > limited["retained_units"]
                and full["retained_weight_bytes"] > limited["retained_weight_bytes"]
            ):
                raise RuntimeError("weight budget did not reduce retained units and bytes")
        validate_pair(
            data["hematrain"][-1], data["standard"][-1], trial + 1, diagnostic, baseline="standard"
        )
        if on_pair is not None:
            on_pair(
                dict(
                    trial=trial + 1,
                    id=identifier,
                    switch=switch,
                    environment=signature,
                    runs={arm: records[-1] for arm, records in data.items()},
                )
            )
        print(f"Verified pair {trial + 1} of {repeats}", flush=True)
    result = {
        "id": identifier,
        "environment": signature,
        "switch": switch,
        "hosts": source["cluster"]["target_nodes"],
        "micro_batch": source["cluster"]["micro_batch"],
        "runs": data,
        "paired": paired_rates(data, "standard"),
        "launch_ratio": median(launch_ratios(data)),
    }
    if switch == "scale_out":
        result["prefix_sharing"] = Train.parse(source["train"]).prefix_sharing
        result["reference_hosts"] = source["cluster"]["min_nodes"]
        result["parallel_efficiency"] = (
            result["paired"]["median"] * result["reference_hosts"] / result["hosts"]
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument(
        "--switch",
        choices=SWITCHES,
        default=SWITCHES[0],
        help="full_retention lifts the configured weight budget in one arm and requires space for the full gathered model",
    )
    p.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=3600, help="wall-clock seconds per invocation")
    args = p.parse_args()
    if args.timeout < 1:
        p.error("timeout must be positive")
    diagnostic = args.report.with_name(args.report.name + ".rejected")
    if any(os.path.lexists(f) or not f.parent.is_dir() for f in (args.report, diagnostic)):
        p.error("choose a fresh report path in an existing directory")
    source = decode(args.job.read_text())
    with tempfile.TemporaryDirectory(prefix="hematrain-pair-") as directory:
        path = Path(directory) / "job.json"

        def execute(command, job):
            path.write_text(json.dumps(job))
            return launch_native(
                [args.launcher, command, path],
                env=dict(os.environ, HEMATRAIN_PYTHON=sys.executable),
                timeout=args.timeout,
            )

        result = race(
            source, args.switch, args.warmup, args.steps, args.repeats, execute, diagnostic=diagnostic
        )
        write_new(args.report, result)
        summary = {"switch": args.switch, **result["paired"], "launch_ratio": result["launch_ratio"]}
        if args.switch == "scale_out":
            summary.update(
                hosts=result["hosts"],
                reference_hosts=result["reference_hosts"],
                parallel_efficiency=result["parallel_efficiency"],
            )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

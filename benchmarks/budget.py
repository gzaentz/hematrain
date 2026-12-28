"""Four balanced CPU jobs per seed, from the same one-epoch BANKING77 parent."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from statistics import median

from hematrain import __version__
from hematrain.config import Train, decode

from . import holdout, online
from .compare import launch_native, write_new
from .online import check
from .policy_steps import digest
from .pretrained import DIGESTS, directory_identity, evaluate, public_splits, read_model
from .remote_reference import dependencies

SEEDS = tuple(range(48, 56))
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB") * 2
ARMS = {"A": ("hematrain", 1), "B": ("trl", 1), "C": ("hematrain", 4), "D": ("trl", 4)}
CLUSTER = dict(
    nodes=[dict(host="local", address="127.0.0.1")],
    workers=2,
    target_nodes=1,
    min_nodes=1,
    global_batch=4,
    micro_batch=2,
    retries=0,
)


def worker(spec, rank):
    import torch
    import torch.distributed as dist

    from hematrain.distributed import connect, emit

    job = decode(spec.read_text())
    cfg = Train.parse(job["train"])
    plan = dict(CLUSTER, world=2, port=job["cluster"]["port"])
    check(job["cluster"] == dict(CLUSTER, port=plan["port"]), "expected local CPU placement")
    os.environ.update(LOCAL_WORLD_SIZE="2", ACCELERATE_USE_CPU="true")
    torch.set_num_threads(1)
    connect(cfg, plan, 0, rank)
    try:
        check(dist.get_backend() == "gloo", "expected Gloo")
        row = online.train_trl(cfg, rank)
        began = time.perf_counter()
        evidence = dict(
            rank=rank,
            versions=dependencies("trl"),
            torch=str(torch.__version__),
            parent=digest(Path(cfg.adapter) / "adapter_model.safetensors"),
            config_sha256=digest(Path(cfg.output) / "export" / "adapter_config.json"),
            trl_source_sha256={
                name: digest(distribution("trl").locate_file("trl/trainer/" + name))
                for name in ("grpo_trainer.py", "utils.py")
            },
            **row,
        )
        evidence["verification_seconds"] += time.perf_counter() - began
        emit("trl", **evidence)
    finally:
        dist.destroy_process_group()


def launch(args, seed, arm, data):
    trainer, epochs = ARMS[arm]
    native = trainer == "hematrain"
    dest = args.out / f"{seed}-{arm}"
    spec = dest.with_suffix(".json")
    check(not os.path.lexists(dest), "nonempty run path")
    settings = online.settings(seed, native)
    settings.update(steps=epochs * online.STEPS, keep_last=8)
    cfg = dict(
        data=str(data), model=str(args.model), adapter=str(args.adapter), output=str(dest), **settings
    )
    Train.parse(cfg)
    write_new(spec, dict(cluster=dict(CLUSTER, port=args.port), train=cfg))
    env = dict(os.environ, HEMATRAIN_PYTHON=sys.executable)

    def run(command, name):
        try:
            return launch_native(command, env=env, timeout=args.timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            output = exc.output or b""
            with spec.with_suffix(f".{name}.failed").open("xb") as f:
                f.write(output if isinstance(output, bytes) else output.encode())
            raise

    def trl_worker(rank):
        (row,) = run(
            [sys.executable, "-m", "benchmarks.budget", "--worker", spec, "--rank", str(rank)],
            f"rank-{rank}",
        )
        check(row.pop("event") == "trl", "TRL rank result")
        return row

    started = time.perf_counter()
    if native:
        events = run([args.launcher, "run", spec], "native")
    else:
        with ThreadPoolExecutor(2) as pool:
            ranks = list(pool.map(trl_worker, (0, 1)))
    elapsed = time.perf_counter() - started
    if not native:
        online.match_ranks(ranks)
        return dest / "export", dict(ranks=ranks, seconds=elapsed)

    (ready,) = [e for e in events if e["event"] == "ready"]
    done = events[-1]
    export = dest / f"adapter-{cfg['steps']:012d}"
    check(done["event"] == "done" and Path(done.pop("adapter")) == export, "expected final export")
    from hematrain.model import _verify_export

    marker = _verify_export(
        export, step=cfg["steps"], fingerprint=ready["fingerprint"], base_id=directory_identity(DIGESTS)
    )
    checkpoints = []
    for path in sorted((dest / "checkpoints").glob("blood-ckpt-*")):
        m = decode((path / "manifest.json").read_text())
        check(
            m["run_fingerprint"] == ready["fingerprint"] and digest(path / "state.pt") == m["sha256"],
            "invalid training checkpoint",
        )
        checkpoints.append(m["step"])
    keys = "attempt step world cursor committed loss sequence_count tokens reward_mean".split()
    steps = [{k: row[k] for k in keys} for row in events if row["event"] == "step"]
    return export, dict(
        ready=ready, done=done, steps=steps, manifest=marker, checkpoints=checkpoints, seconds=elapsed
    )


def export_id(path):
    """Separate the physical PEFT config digest from its portable settings."""
    file = path / "adapter_config.json"
    cfg = decode(file.read_text())
    cfg.pop("base_model_name_or_path")
    cfg["target_modules"] = sorted(cfg["target_modules"])
    normalized = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        adapter_sha256=digest(path / "adapter_model.safetensors"),
        config_sha256=digest(file),
        settings_sha256=hashlib.sha256(normalized).hexdigest(),
    )


def grade(args, path, official, reserved):
    before = export_id(path)
    first = evaluate(args.model, path, held_out=official, batch_size=16, double_weights=True)
    second = evaluate(args.model, path, held_out=reserved, batch_size=16, double_weights=True)
    check(before == export_id(path), "export changed during grading")
    return dict(evaluation=first, reserved=second, **before)


def environment(args):
    from .peer_launch import sources

    hardware = (
        subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if sys.platform == "darwin"
        else platform.processor() or platform.machine()
    )
    return dict(
        hardware=hardware,
        platform=platform.platform(),
        python=platform.python_version(),
        versions=dependencies("trl"),
        runtime=__version__,
        launcher=digest(args.launcher),
        sources=list(sources(("guest", "online", "policy_steps", "holdout", "budget"))),
        grading_weights="float64",
        model=directory_identity(DIGESTS),
        data=online.SHARD,
        reserved=holdout.SHA,
        settings=online.SETTINGS,
        cluster=CLUSTER,
    )


def collect(args):
    from hematrain.model import _verify_export

    args.out.mkdir(parents=True)
    data = args.out / "policy-data"
    data.mkdir()
    read_model(args.model)
    _, prompts, official = public_splits(args.banking77)
    reserved = holdout.reserved(args.banking77)
    with (data / "train.jsonl").open("x") as f:
        for row in prompts:
            print(json.dumps(row), file=f)
    check(digest(data / "train.jsonl") == online.SHARD, "policy inputs")
    parent = _verify_export(args.adapter, step=48, base_id=directory_identity(DIGESTS))
    original = dict(manifest=parent, **grade(args, args.adapter, official, reserved))
    raw = dict(environment=environment(args), parent=original, trials=[])
    write_new(args.out / "initial.json", raw)
    for seed, order in zip(SEEDS, ORDERS, strict=True):
        trial = dict(seed=seed, order=order)
        for arm in order:
            check(_verify_export(args.adapter) == parent, "changed parent")
            export, row = launch(args, seed, arm, data)
            # Preserve the untampered training trace even if a greedy grade disagrees.
            write_new(args.out / f"training-{seed}-{arm}.json", row)
            row.update(grade(args, export, official, reserved))
            check(
                row["settings_sha256"] == original["settings_sha256"], "unexpected adapter configuration"
            )
            write_new(args.out / f"result-{seed}-{arm}.json", row)
            trial[arm] = row
            print(seed, arm, round(row["seconds"], 2), row["evaluation"]["exact_with_eos"], flush=True)
        verify_trial(trial, raw)
        raw["trials"].append(trial)
    check(environment(args) == raw["environment"], "benchmark changed while running")
    summarize(raw)
    return raw


def verify_trial(trial, raw):
    parent = raw["parent"]
    env = raw["environment"]
    for native, reference, epochs in (("A", "B", 1), ("C", "D", 4)):
        a, b = trial[native], trial[reference]
        online.check_training(dict(seed=trial["seed"], hematrain=a, trl=b), parent, epochs=epochs)
        check(a["checkpoints"] == list(range(4, epochs * online.STEPS + 1, 4)), "native saves")
        ready = a["ready"]
        check(
            ready["indexer"] == "blood"
            and ready["runtime"] == env["runtime"]
            and ready["mode"] == "grpo"
            and ready["device"] == "cpu"
            and ready["dtype"] == "float32"
            and ready["strategy"] == "ddp"
            and ready["global_batch"] == 4
            and ready["attempt"] == 0
            and ready["gradient_compression"] == "none"
            and not ready["retain_rollout_weights"],
            "worker",
        )
        for row in (a, b):
            check(row["settings_sha256"] == parent["settings_sha256"], "adapter settings")
            check(row["reserved"]["checked_generations"] == sum(holdout.SIZES), "reserved grades")
        check(
            a["config_sha256"] == a["manifest"]["files"]["adapter_config.json"]["sha256"],
            "native config",
        )
        for rank in b["ranks"]:
            check(0 <= rank["verification_seconds"] < b["seconds"], "TRL verification time")
            check(rank["versions"] == env["versions"], "reference versions")
            check(rank["config_sha256"] == b["config_sha256"], "TRL config")


def dominates(candidate, baseline):
    return (
        candidate["seconds"] < baseline["seconds"]
        and candidate["official"] >= baseline["official"]
        and candidate["balanced"] >= baseline["balanced"]
    )


def summarize(raw):
    from .report import check_scores

    env = raw["environment"]
    check(
        env["cluster"] == CLUSTER
        and env["settings"] == online.SETTINGS
        and env["model"] == directory_identity(DIGESTS)
        and env["data"] == online.SHARD
        and env["reserved"] == holdout.SHA
        and env["grading_weights"] == "float64",
        "budget inputs",
    )
    parent = raw["parent"]
    check_scores(parent["evaluation"], 160, "budget parent")
    check(
        parent["evaluation"]["checked_generations"] == 160
        and parent["manifest"]["step"] == 48
        and parent["manifest"]["base_id"] == env["model"]
        and all(
            parent[k] == parent["manifest"]["files"][filename]["sha256"]
            for k, filename in (
                ("adapter_sha256", "adapter_model.safetensors"),
                ("config_sha256", "adapter_config.json"),
            )
        ),
        "starting export",
    )
    start = parent["reserved"]["outcomes"]
    holdout.metrics(parent["reserved"], start)
    check([t["seed"] for t in raw["trials"]] == list(SEEDS), "budget seeds")
    rows = []
    for t, order in zip(raw["trials"], ORDERS, strict=True):
        check(t["order"] == order and set(t) == {"order", "seed", *ARMS}, "budget launch order")
        verify_trial(t, raw)
        row = dict(seed=t["seed"], order=order)
        for arm in ARMS:
            result = t[arm]
            metrics = holdout.metrics(result["reserved"], start)
            row[arm] = dict(
                seconds=result["seconds"],
                official=result["evaluation"]["exact_with_eos"],
                official_nll=result["evaluation"]["target_nll"],
                balanced=metrics["balanced"],
                nll=metrics["nll"],
                exact=metrics["exact"],
                fixes=metrics["fixes"],
                losses=metrics["losses"],
            )
        # A conservative sensitivity test subtracts both ranks' verification
        # intervals, including overlap, from TRL alone. The primary clock is unchanged.
        checked = sum(r["verification_seconds"] for r in t["B"]["ranks"])
        row["reference_less_checks"] = row["B"]["seconds"] - checked
        check(row["reference_less_checks"] > 0, "TRL clock")
        row["met"] = dominates(row["C"], row["B"])
        rows.append(row)
    medians = {arm: {k: median(row[arm][k] for row in rows) for k in rows[0][arm]} for arm in ARMS}
    wins = sum(row["met"] for row in rows)
    sensitivity = sum(row["met"] and row["C"]["seconds"] < row["reference_less_checks"] for row in rows)
    return dict(
        rows=rows,
        medians=medians,
        wins=wins,
        sensitivity=sensitivity,
        met=wins >= 6 and dominates(medians["C"], medians["B"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    for key in ("model", "banking77", "adapter", "out"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    parser.add_argument("--port", type=int, default=29761)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.worker or args.rank is not None:
        if not args.worker or args.rank is None:
            parser.error("missing rank arguments")
        worker(args.worker, args.rank)
        return
    if not all((args.model, args.banking77, args.adapter, args.out)):
        parser.error("specify --model, --banking77, --adapter and a fresh --out")
    if not 1024 <= args.port <= 65535 or not 1 <= args.timeout <= 86400:
        parser.error("invalid port or timeout")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    raw = collect(args)
    write_new(args.out / "budget.json", raw)
    report = summarize(raw)
    print(f"Met both quality requirements and finished sooner in {report['wins']}/{len(SEEDS)} seeds.")
    print("Overall criterion met:", report["met"])


if __name__ == "__main__":
    main()

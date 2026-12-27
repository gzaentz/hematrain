#!/usr/bin/env python3
"""Prove replay by killing one of this command's own local worker processes."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil


def run(root, job, launcher, inject):
    label = "killed" if inject else "clean"
    spec = root / f"{label}.json"
    output = root / label
    job["train"]["output"] = str(output)
    spec.write_text(json.dumps(job))
    events = []
    killed = None
    killed_at = None
    recovery = None
    env = dict(os.environ, HEMATRAIN_PYTHON=sys.executable)
    with subprocess.Popen([launcher, "run", spec], env=env, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith('{"event"'):
                    continue
                event = json.loads(line)
                events.append(event)
                if event["event"] == "ready" and killed is not None:
                    recovery = time.perf_counter() - killed
                if (
                    inject
                    and killed is None
                    and event["event"] == "step"
                    and event["step"] >= 4 + job["train"].get("local_steps", 1)
                    and event["durable_step"] == 4
                ):
                    ranks = [
                        p
                        for p in psutil.Process(proc.pid).children(recursive=True)
                        if p.cmdline()[-2:] == ["-m", "hematrain.worker"]
                    ]
                    if len(ranks) != job["cluster"]["workers"]:
                        raise RuntimeError(
                            f"expected {job['cluster']['workers']} ranks, found {len(ranks)}"
                        )
                    killed_at = event["step"]
                    killed = time.perf_counter()
                    ranks[-1].kill()
            if proc.wait(timeout=30):
                raise RuntimeError("training failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    ready = [e for e in events if e["event"] == "ready"]
    if not ready or events[-1]["event"] != "done":
        raise RuntimeError("missing final export")
    expected = job["train"].get("gradient_compression", "none")
    if any(e["gradient_compression"] != expected for e in ready):
        raise RuntimeError("unexpected gradient compression")
    for setting in ("prefix_sharing", "retain_rollout_weights"):
        if any(e[setting] != job["train"].get(setting, False) for e in ready):
            raise RuntimeError(f"unexpected {setting} setting")
    if inject and (len(ready) != 2 or recovery is None or ready[1]["step"] != 4):
        raise RuntimeError(f"expected exactly one recovery at step 4, got {ready}")
    return output, ready[-1]["fingerprint"], events, recovery, killed_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    parser.add_argument("--strategy", choices=["ddp", "fsdp", "hsdp", "diloco"], default="ddp")
    parser.add_argument("--job", type=Path, default=Path("examples/local.json"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--port", type=int, default=29840)
    parser.add_argument("--async-checkpoint", action="store_true")
    codecs = parser.add_mutually_exclusive_group()
    codecs.add_argument("--fp16", dest="compression", action="store_const", const="fp16")
    codecs.add_argument("--compression", choices=["fp16", "int8", "int12"])
    parser.add_argument("--prefix-sharing", action="store_true")
    parser.add_argument("--retain-rollout-weights", action="store_true")
    args = parser.parse_args()
    if args.compression and args.strategy != "ddp":
        parser.error("compression requires --strategy ddp")
    job = json.loads(args.job.read_text())
    job["cluster"].update(
        nodes=[{"host": "local", "address": "127.0.0.1"}],
        workers=4 if args.strategy == "hsdp" else 2,
        target_nodes=1,
        min_nodes=1,
        retries=1,
        port=args.port,
    )
    job["train"].update(
        strategy=args.strategy,
        async_checkpoint=args.async_checkpoint,
        checkpoint_every=4,
        steps=12,
        device="cpu",
        dtype="float32",
        timeout_seconds=60,
    )
    if args.strategy in ("diloco", "hsdp"):
        job["cluster"]["replica_workers"] = job["cluster"]["workers"] // 2
    if args.compression:
        job["train"].update(gradient_compression=args.compression)
    if args.prefix_sharing:
        job["train"]["prefix_sharing"] = True
        if job["train"].get("mode", "sft") == "sft":
            job["cluster"]["micro_batch"] = job["cluster"]["global_batch"] // job["cluster"]["workers"]
    if args.retain_rollout_weights:
        if args.strategy not in ("fsdp", "hsdp") or job["train"].get("mode") != "grpo":
            parser.error("weight retention requires sharded GRPO")
        job["train"].update(retain_rollout_weights=True, max_new_tokens=4)
    if args.strategy == "diloco":
        job["train"].update(local_steps=2, outer_lr=0.7, outer_momentum=0.9)
        if job["train"].get("mode", "sft") == "sft":
            job["train"]["lr"] = 0.005
    with TemporaryDirectory(prefix="hematrain-replay-") as folder:
        clean = run(Path(folder), job, args.launcher, False)
        replay = run(Path(folder), job, args.launcher, True)
        import torch
        from safetensors.torch import load_file

        from hematrain.checkpoint import CheckpointStore

        def load(result):
            output, identity, events, _, _ = result
            final = CheckpointStore(output / "checkpoints", run_fingerprint=identity).load_latest()
            adapter = load_file(Path(events[-1]["adapter"]) / "adapter_model.safetensors")
            return final, adapter

        expected, adapter = load(clean)
        actual, recovered = load(replay)

        def identical(a, b, name):
            if type(a) is not type(b):
                raise RuntimeError(f"{name}: different types")
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise RuntimeError(f"{name}: different keys")
                for key in a:
                    identical(a[key], b[key], f"{name}.{key}")
            elif isinstance(a, (list, tuple)):
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    identical(x, y, f"{name}[{i}]")
            elif isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda error: f"{name}: {error}")
            elif a != b:
                raise RuntimeError(f"{name}: values differ")

        identical(actual, expected, "checkpoint")
        identical(recovered, adapter, "export")
        losses = [
            {e["step"]: e["loss"] for e in res[2] if e["event"] == "step"} for res in [clean, replay]
        ]
        expected_steps = list(
            range(job["train"].get("local_steps", 1), 13, job["train"].get("local_steps", 1))
        )
        if losses[0] != losses[1] or sorted(losses[0]) != expected_steps:
            raise RuntimeError("step losses did not reproduce")
        if not any(e.get("grad_norm", 0) > 0 for e in replay[2]):
            raise RuntimeError("no gradient signal")
        result = {
            "mode": job["train"].get("mode", "sft"),
            "strategy": args.strategy,
            "gradient_compression": job["train"].get("gradient_compression", "none"),
            "prefix_sharing": job["train"].get("prefix_sharing", False),
            "retain_rollout_weights": job["train"].get("retain_rollout_weights", False),
            "max_new_tokens": job["train"].get("max_new_tokens")
            if job["train"].get("mode") == "grpo"
            else None,
            "micro_batch": job["cluster"]["micro_batch"],
            "world": job["cluster"]["workers"],
            "replica_workers": job["cluster"].get("replica_workers", job["cluster"]["workers"]),
            "signal": "SIGKILL",
            "after_step": replay[4],
            "async_checkpoint": args.async_checkpoint,
            "resumed_step": 4,
            "restart_seconds": round(replay[3], 4),
            "final_step": actual["step"],
            "adapter_tensors": len(adapter),
            "losses": [losses[0][i] for i in expected_steps],
            "exact_match": ["adapter", "optimizer", "rng", "data_cursor", "export", "losses"],
        }
        print(json.dumps(result, indent=2))
        if args.report:
            args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

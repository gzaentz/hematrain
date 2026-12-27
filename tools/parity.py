#!/usr/bin/env python3
"""Compare offline CPU LoRA updates through the Blood launcher across four layouts."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# No model downloads or telemetry are needed for this test.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch  # noqa: E402

from hematrain.model import tiny  # noqa: E402


def create_fixture(root: Path) -> tuple[Path, Path]:
    """Save real HF shards and make examples with unequal numbers of target tokens."""
    torch.manual_seed(2718)
    model, tokenizer = tiny()
    snapshot = root / "snapshot"
    model.save_pretrained(snapshot, max_shard_size="20KB", safe_serialization=True)
    tokenizer.save_pretrained(snapshot)
    shards = list(snapshot.glob("*.safetensors"))
    if len(shards) < 2 or not (snapshot / "model.safetensors.index.json").is_file():
        raise RuntimeError("fixture was not saved as a sharded safetensors snapshot")
    data = root / "data"
    data.mkdir()
    records = [
        {
            "prompt": f"Question {i}: {'context ' * (i % 4 + 1)}",
            "response": f"Answer {i}: {'detail ' * (i % 5 + 1)}",
        }
        for i in range(13)
    ]
    (data / "train.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    lengths = {len(tokenizer.encode(record["response"], add_special_tokens=False)) for record in records}
    if len(lengths) < 2:
        raise RuntimeError("fixture must contain unequal target lengths")
    return snapshot, data


def run_launcher(
    root: Path,
    label: str,
    snapshot: Path,
    data: Path,
    launcher: Path,
    workers: int,
    strategy: str,
    port: int,
    steps: int,
    initial: int = 0,
) -> tuple[Path, list[dict]]:
    # Fail early if the requested loopback port belongs to another process.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    output = root / label
    job = {
        "cluster": {
            "nodes": [{"host": "local", "address": "127.0.0.1"}],
            "workers": workers,
            "target_nodes": 1,
            "min_nodes": 1,
            "global_batch": 4,
            "micro_batch": 2 if label == "single" else 1,
            "retries": 0,
            "port": port,
        },
        "train": {
            "data": str(data),
            "output": str(output),
            "model": str(snapshot),
            "strategy": strategy,
            "steps": steps,
            "device": "cpu",
            "dtype": "float32",
            "mode": "sft",
            "seed": 42,
            "max_length": 96,
            "lr": 0.005,
            "clip": 1.0,
            "lora_rank": 4,
            "lora_alpha": 8,
            "prefetch": 0,
            "checkpoint_every": 1,
            "keep_last": steps,
            "timeout_seconds": 120,
        },
    }
    if strategy == "hsdp":
        job["cluster"]["replica_workers"] = 2
    # Every step is staged. A drained run must retain each durable snapshot.
    job["train"]["async_checkpoint"] = strategy in ("hsdp", "fsdp")
    spec = root / f"{label}.json"
    spec.write_text(json.dumps(job), encoding="utf-8")
    env = dict(
        os.environ,
        HEMATRAIN_PYTHON=sys.executable,
        HEMATRAIN_INDEXER=str(launcher),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=str(ROOT),
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [str(launcher), "run", str(spec)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=max(180, steps * 30))
    except subprocess.TimeoutExpired as exc:
        # Only terminate the process group created by this test.
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
        raise RuntimeError(f"{label}: launcher timed out") from exc
    if proc.returncode:
        raise RuntimeError(
            f"{label}: launcher exit {proc.returncode}\n"
            f"stdout: {stdout[-3000:]}\nstderr: {stderr[-8000:]}"
        )
    events = []
    for line in stdout.splitlines():
        if line.startswith('{"event"'):
            events.append(json.loads(line))
    ready = [event for event in events if event["event"] == "ready"]
    updates = [event for event in events if event["event"] == "step"]
    done = [event for event in events if event["event"] == "done"]
    if (
        len(ready) != 1
        or ready[0]["world"] != workers
        or ready[0]["step"] != initial
        or len(done) != 1
        or done[0]["resumed_from"] != initial
        or [event["step"] for event in updates] != list(range(initial + 1, steps + 1))
        or any(event["world"] != workers for event in updates)
    ):
        raise RuntimeError(f"{label}: missing or unexpected training events")
    return output, updates


def checkpoints(output: Path, steps: int) -> dict:
    """Read only checkpoints produced in this test's private temporary directory."""
    result = {}
    for folder in (output / "checkpoints").glob("blood-ckpt-*"):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        state_path = folder / "state.pt"
        import hashlib

        with state_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["sha256"] or state_path.stat().st_size != manifest["size"]:
            raise RuntimeError(f"checkpoint integrity mismatch: {folder.name}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        step = state["step"]
        if step != manifest["step"] or step in result:
            raise RuntimeError("invalid or duplicate checkpoint step")
        result[step] = state["adapter_state"]
    if set(result) != set(range(1, steps + 1)):
        raise RuntimeError(f"expected checkpoints 1..{steps}, got {sorted(result)}")
    return result


def compare(
    reference: tuple[Path, list[dict]],
    candidate: tuple[Path, list[dict]],
    steps: int,
    atol: float,
    rtol: float,
    loss_atol: float,
) -> dict:
    base = checkpoints(reference[0], steps)
    other = checkpoints(candidate[0], steps)
    per_step = []
    for ref_event, event in zip(reference[1], candidate[1], strict=True):
        step = event["step"]
        expected, actual = base[step], other[step]
        if expected.keys() != actual.keys() or not expected:
            raise RuntimeError(f"step {step}: adapter keys differ or are empty")
        max_abs = 0.0
        tensor_ok = True
        for key in expected:
            a, b = expected[key], actual[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise RuntimeError(f"step {step}: incompatible tensor {key}")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise RuntimeError(f"step {step}: nonfinite tensor {key}")
            max_abs = max(max_abs, (a - b).abs().max().item())
            tensor_ok &= torch.allclose(a, b, atol=atol, rtol=rtol)
        loss_diff = abs(ref_event["loss"] - event["loss"])
        same_data = ref_event["tokens"] == event["tokens"] and ref_event["cursor"] == event["cursor"]
        passed = bool(tensor_ok and same_data and math.isfinite(loss_diff) and loss_diff <= loss_atol)
        per_step.append(
            {
                "step": step,
                "passed": passed,
                "max_adapter_abs_diff": max_abs,
                "loss_abs_diff": loss_diff,
                "same_tokens_and_cursor": same_data,
                "reference_loss": ref_event["loss"],
                "candidate_loss": event["loss"],
            }
        )
    return {
        "passed": all(row["passed"] for row in per_step),
        "steps": per_step,
        "adapter_tensors": len(base[steps]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=ROOT / "bin" / "hematrain")
    parser.add_argument("--port", type=int, default=29540, help="first of four loopback ports")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument(
        "--resize", action="store_true", help="shrink by half then restore the original ranks"
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65532 or not 2 <= args.steps <= 100:
        parser.error("port must be 1024..65532 and steps must be 2..100")
    if args.resize and args.steps < 3:
        parser.error("resize needs at least one step in each of three placements")
    launcher = args.launcher.resolve(strict=True)
    atol, rtol, loss_atol = 2e-6, 2e-4, 3e-5
    report = {
        "passed": False,
        "device": "cpu",
        "global_batch": 4,
        "micro_batch_per_rank": {"single": 2, "ddp2": 1, "fsdp2": 1, "hsdp4": 1},
        "accumulation_steps": {"single": 2, "ddp2": 2, "fsdp2": 2, "hsdp4": 1},
        "steps": args.steps,
        "adapter_atol": atol,
        "adapter_rtol": rtol,
        "loss_atol": loss_atol,
        "snapshot": "local sharded HF Llama",
    }
    try:
        torch.set_num_threads(1)
        with TemporaryDirectory(prefix="hematrain-parity-") as folder:
            root = Path(folder)
            snapshot, data = create_fixture(root)
            runs = {}
            if args.resize:
                del report["accumulation_steps"]
                report["placements"] = {}
            for i, (label, workers, strategy) in enumerate(
                (("single", 1, "ddp"), ("ddp2", 2, "ddp"), ("fsdp2", 2, "fsdp"), ("hsdp4", 4, "hsdp"))
            ):
                worlds = [workers, workers // 2, workers] if args.resize and workers > 1 else [workers]
                initial, events = 0, []
                for segment, world in enumerate(worlds, 1):
                    end = args.steps * segment // len(worlds)
                    output, updates = run_launcher(
                        root,
                        label,
                        snapshot,
                        data,
                        launcher,
                        world,
                        strategy,
                        args.port + i,
                        end,
                        initial,
                    )
                    if args.resize:
                        report["placements"].setdefault(label, []).append(
                            dict(
                                world=world,
                                resumed_from=initial,
                                through_step=end,
                                accumulate=4 // world // report["micro_batch_per_rank"][label],
                            )
                        )
                    initial = end
                    events.extend(updates)
                runs[label] = output, events
            report["comparisons"] = {
                label: compare(runs["single"], runs[label], args.steps, atol, rtol, loss_atol)
                for label in ("ddp2", "fsdp2", "hsdp4")
            }
            report["passed"] = all(result["passed"] for result in report["comparisons"].values())
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

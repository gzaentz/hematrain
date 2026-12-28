"""Alternate HemaTrain and a reference on an identical workload."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from hematrain import __version__

RTOL, ATOL = 1e-4, 1e-5
BASELINES = {
    "trl": "TRL",
    "trl-shared": "TRL loop with HemaTrain loss",
    "torch": "PyTorch",
    "previous": "Previous HemaTrain",
    "deepspeed": "DeepSpeed ZeRO-2",
}


def write_new(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def validate_pair(
    native, reference, trial, diagnostic=None, *, baseline="trl", workload=None, environment=None
):
    """Keep failure traces separate from accepted timing records."""
    work = ("samples", "steps", "warmup", "global_batch", "tokens")
    if any(native[k] != reference[k] for k in work):
        raise RuntimeError(f"incomparable workload in trial {trial}")
    if any(
        native.get(k) != reference.get(k) for k in ("rollout_trace", "policy_updates", "completions")
    ):
        raise RuntimeError(f"incomparable GRPO outcomes in trial {trial}")
    rows = (native, reference)
    if baseline != "previous" and native.get("action_sha256") != reference.get("action_sha256"):
        raise RuntimeError(f"different GRPO trajectories in trial {trial}")
    if any(len(r["losses"]) != native["steps"] for r in rows):
        raise RuntimeError(f"incomplete loss trace in trial {trial}")
    pairs = list(zip(native["losses"], reference["losses"], strict=True))
    start = native["warmup"] + 1
    # The initial TRL experiment kept only measured losses. New trials
    # include warmup for all baselines and cannot omit one side's trace.
    check_warmup = baseline != "trl" or any("warmup_losses" in r for r in rows)
    if check_warmup:
        if any("warmup_losses" not in r or len(r["warmup_losses"]) != native["warmup"] for r in rows):
            raise RuntimeError(f"incomplete warmup loss trace in trial {trial}")
        pairs = list(zip(native["warmup_losses"], reference["warmup_losses"], strict=True)) + pairs
        start = 1
    if any(not math.isfinite(loss) for pair in pairs for loss in pair):
        raise RuntimeError(f"non-finite loss in trial {trial}")
    bad = [
        step
        for step, (a, b) in enumerate(pairs, start)
        if not math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
    ]
    if bad:
        error = max(abs(a - b) for a, b in pairs)
        if diagnostic:
            report = {
                "accepted": False,
                "trial": trial,
                "work": {k: native[k] for k in work},
                "rtol": RTOL,
                "atol": ATOL,
                "mismatched_steps": bad,
                "max_abs_loss_difference": error,
                "hematrain": native["losses"],
                baseline: reference["losses"],
            }
            if workload:
                report["dataset"] = workload
            if environment is not None:
                report["environment"] = environment
                report["native_worker"] = native["worker"]
                report["native_boot_digests"] = native["boot_digests"]
                report["native_sources"] = native["sources"]
                report["native_threads"] = native["threads"]
            if check_warmup:
                report["hematrain_warmup"] = native["warmup_losses"]
                report[baseline + "_warmup"] = reference["warmup_losses"]
            write_new(diagnostic, report)
        raise RuntimeError(
            f"incomparable training outcomes in trial {trial}, first mismatch at step {bad[0]}, "
            f"max loss difference {error}"
        )


def run_ddp(spec: Path, warmup: int, env: dict, timeout: int, baseline: str) -> dict:
    """Launch exactly two ranks with a pre-bound loopback rendezvous socket."""
    children = []
    reports = [spec.parent / f"{baseline}-rank-{rank}.json" for rank in range(2)]
    module = "trl_baseline" if baseline in ("trl", "trl-shared") else "torch_baseline"
    name = BASELINES[baseline]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
            bound.bind(("127.0.0.1", 0))
            port = bound.getsockname()[1]
            for rank in range(2):
                command = [
                    sys.executable,
                    "-m",
                    f"benchmarks.{module}",
                    str(spec),
                    "--paired-worker",
                    "--rank",
                    str(rank),
                    "--port",
                    str(port),
                    "--warmup",
                    str(warmup),
                    "--report",
                    str(reports[rank]),
                ]
                if baseline == "deepspeed":
                    command.append("--zero2")
                if baseline == "trl-shared":
                    command.append("--shared-loss")
                if rank == 0:
                    command.extend(["--listen-fd", str(bound.fileno())])
                children.append(
                    subprocess.Popen(
                        command,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        start_new_session=True,
                        pass_fds=(bound.fileno(),) if rank == 0 else (),
                    )
                )
        deadline = time.monotonic() + timeout
        while True:
            statuses = [child.poll() for child in children]
            if any(status is not None and status != 0 for status in statuses):
                raise RuntimeError(f"{name} paired workers failed: {statuses}")
            if all(status == 0 for status in statuses):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{name} paired workers exceeded {timeout}s")
            time.sleep(0.1)
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=3)
    ranks = [json.loads(path.read_text()) for path in reports]
    return aggregate_ranks(ranks, baseline)


def aggregate_ranks(ranks: list[dict], baseline: str) -> dict:
    """Use the slowest rank and largest process RSS for each paired trial."""

    def matching_trace(key, length):
        return all(key in r and len(r[key]) == length for r in ranks) and all(
            math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
            for a, b in zip(ranks[0][key], ranks[1][key], strict=True)
        )

    if (
        len(ranks) != 2
        or [r["rank"] for r in ranks] != [0, 1]
        or any(
            ranks[0][key] != ranks[1][key]
            for key in ("steps", "warmup", "global_batch", "samples", "tokens")
        )
        or not math.isclose(ranks[0]["final_loss"], ranks[1]["final_loss"], rel_tol=1e-5, abs_tol=1e-6)
        or not matching_trace("losses", ranks[0]["steps"])
        or (
            any("warmup_losses" in r for r in ranks)
            and not matching_trace("warmup_losses", ranks[0]["warmup"])
        )
    ):
        raise RuntimeError(f"{BASELINES[baseline]} ranks disagree")
    if baseline == "deepspeed" and any(
        r["zero_stage"] != 2
        or r["partitions"] != [2]
        or r["skipped_steps"] != 0
        or r["updates"] != r["steps"] + r["warmup"]
        for r in ranks
    ):
        raise RuntimeError("expected two optimizer partitions and all ZeRO-2 updates")
    if baseline in ("trl", "trl-shared"):
        expected = "hematrain" if baseline == "trl-shared" else "trl"
        if any(
            r.get("loss_implementation") != expected or r.get("updates") != r["steps"] + r["warmup"]
            for r in ranks
        ):
            raise RuntimeError(f"expected {expected} loss and all TRL updates on both ranks")
    result = dict(ranks[0])
    result.pop("rank")
    result["seconds"] = max(r["seconds"] for r in ranks)
    result["samples_per_second"] = result["samples"] / result["seconds"]
    result["tokens_per_second"] = result["tokens"] / result["seconds"]
    result["rank_peak_rss_bytes"] = [r["peak_rss_bytes"] for r in ranks]
    result["peak_rss_bytes"] = max(result["rank_peak_rss_bytes"])
    return result


def installed_version(path, env):
    """Verify both executable and import origin in the comparison checkout."""
    check = (
        "from pathlib import Path; import hematrain; "
        "assert Path(hematrain.__file__).resolve().parent == Path.cwd()/'hematrain'; "
        "print(hematrain.__version__)"
    )
    version = subprocess.check_output(
        [sys.executable, "-c", check],
        cwd=path,
        env=env,
        text=True,
        timeout=30,
    ).strip()
    result = subprocess.run(
        [path / "bin" / "hematrain", "--version"],
        cwd=path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    tag = version.replace("rc", "-rc.")
    if (result.stderr + result.stdout).strip() != f"hematrain {tag}":
        raise ValueError("version mismatch between previous launcher and worker")
    return version


def launch_native(command, *, env, timeout, cwd=None):
    """Bound a whole launcher session, including local supervisors and SSH clients."""
    with subprocess.Popen(
        command, env=env, cwd=cwd, text=True, stdout=subprocess.PIPE, start_new_session=True
    ) as child:
        try:
            output, _ = child.communicate(timeout=timeout)
        except BaseException:
            # Signal the group even if the leader exited with a child holding stdout.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    child.communicate(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
            raise
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command, output=output)
        return [json.loads(line) for line in output.splitlines() if line.startswith('{"event"')]


def worker_signature(ready, cfg, peak_cuda_bytes):
    """Tie labels to the worker that ran the update, including remote jobs."""
    device = cfg.get("device", "cpu")
    if (
        ready.get("runtime") != __version__
        or ready.get("device") != device
        or ready.get("dtype") != cfg.get("dtype", "float32")
        or ready.get("backend") != ("nccl" if device == "cuda" else "gloo")
        or not ready.get("workload")
        or device == "cuda"
        and (peak_cuda_bytes <= 0 or not ready.get("accelerator"))
        or device == "cpu"
        and peak_cuda_bytes != 0
    ):
        raise RuntimeError("wrong worker version, workload or accelerator backend")
    return {
        k: ready[k]
        for k in (
            "runtime",
            "workload",
            "device",
            "backend",
            "accelerator",
            "dtype",
            "strategy",
            "world",
            "mode",
            "trainable",
            "total",
            "global_batch",
            "gradient_compression",
        )
    }


def native_window(events, *, job, warmup, steps, previous=False):
    """Time complete, consecutive distributed steps without a checkpoint."""
    ready = [e for e in events if e["event"] == "ready"]
    updates = [e for e in events if e["event"] == "step"]
    cluster, cfg = job["cluster"], job["train"]
    expected_length = warmup + steps + 1
    world = cluster["workers"] * cluster["target_nodes"]
    if (
        len(ready) != 1
        or ready[0]["step"] != 0
        or ready[0]["world"] != world
        or ready[0]["global_batch"] != cluster["global_batch"]
        or ready[0]["mode"] != cfg.get("mode", "sft")
        or ready[0]["strategy"] != cfg.get("strategy", "ddp")
        or ready[0]["gradient_compression"]
        != (cfg.get("gradient_compression", "none") if world > 1 else "none")
        or any(
            ready[0].get(k, False) != cfg.get(k, False)
            for k in ("prefix_sharing", "retain_rollout_weights")
        )
        or ready[0].get("rollout_weight_budget_mib", 0) != cfg.get("rollout_weight_budget_mib", 0)
        or events[-1]["event"] != "done"
        or events[-1]["step"] != expected_length
        or events[-1]["resumed_from"] != 0
        or [e["step"] for e in updates] != list(range(1, expected_length + 1))
        or any(e["attempt"] != 0 or e["world"] != world for e in updates)
        or any(e["checkpoint_requested"] or e["committed"] for e in updates[:-1])
        or any(not math.isfinite(e["elapsed"]) or e["elapsed"] <= 0 for e in updates)
        or any(a["elapsed"] >= b["elapsed"] for a, b in zip(updates[:-1], updates[1:], strict=True))
    ):
        raise RuntimeError("unexpected native benchmark window")
    window = updates[warmup:-1]
    extra = {}
    if previous:
        # RC1 ends each step with a synchronous metric collective after
        # optimizer.step. Its protocol has no benchmark event or action digest.
        seconds = window[-1]["elapsed"] - updates[warmup - 1]["elapsed"]
        extra["timer"] = "rank_zero_after_reduction"
    else:
        clocks = [e for e in events if e["event"] == "benchmark"]
        if (
            len(clocks) != 1
            or cfg.get("benchmark_warmup") != warmup
            or clocks[0]["warmup"] != warmup
            or clocks[0]["steps"] != steps
            or clocks[0]["world"] != world
        ):
            raise RuntimeError("missing or invalid synchronized measurement")
        seconds = clocks[0]["seconds"]
        extra["timer"] = "synchronized_rank_max"
        extra["worker"] = worker_signature(ready[0], cfg, events[-1]["peak_cuda_bytes"])
        if cfg.get("mode") == "grpo":
            digest = clocks[0].get("action_sha256", "")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise RuntimeError("missing GRPO action digest")
            extra["action_sha256"] = digest
    tokens = sum(e["tokens"] for e in window)
    if not math.isfinite(seconds) or seconds <= 0 or any(e["tokens"] <= 0 for e in updates):
        raise RuntimeError("invalid measured workload")
    samples = steps * cluster["global_batch"]
    report = {
        **extra,
        "steps": steps,
        "warmup": warmup,
        "global_batch": cluster["global_batch"],
        "seconds": seconds,
        "samples": samples,
        "tokens": tokens,
        "samples_per_second": samples / seconds,
        "tokens_per_second": tokens / seconds,
        "peak_rss_bytes": events[-1]["peak_rss_bytes"],
        "peak_cuda_bytes": events[-1]["peak_cuda_bytes"],
        "final_loss": window[-1]["loss"],
        "losses": [e["loss"] for e in window],
        "warmup_losses": [e["loss"] for e in updates[:warmup]],
    }
    if cfg.get("mode") == "grpo":
        report["policy_updates"] = cfg.get("policy_updates", 1)
        count = cluster["global_batch"] * cfg.get("generations", 4)
        if not all(e["sequence_count"] == count for e in updates):
            raise RuntimeError("incomplete rollout group")
        report["completions"] = count * steps
        report["rollout_trace"] = [
            [e[k] for k in ("tokens", "reward_mean", "zero_std_group_fraction")] for e in updates[:-1]
        ]
    return report


def paired_rates(data, baseline):
    ratios = [
        a["tokens_per_second"] / b["tokens_per_second"]
        for a, b in zip(data["hematrain"], data[baseline], strict=True)
    ]
    return {"ratios": ratios, "median": median(ratios), "wins": sum(x > 1 for x in ratios)}


def medians(data):
    return {
        k: {
            metric: median(row[metric] for row in runs)
            for metric in (
                "tokens_per_second",
                "samples_per_second",
                "peak_rss_bytes",
                "peak_cuda_bytes",
            )
        }
        for k, runs in data.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--diagnostic", type=Path, help="write rejected loss traces here, excluding timings")
    p.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--baseline", choices=tuple(BASELINES), default="trl", help="reference implementation"
    )
    p.add_argument("--model", type=Path, help="local pinned SmolLM2-135M-Instruct snapshot")
    p.add_argument("--banking77", type=Path, help="benchmark the four-intent BANKING77 training set")
    p.add_argument(
        "--prefix-sharing", action="store_true", help="share repeated histories on HemaTrain only"
    )
    p.add_argument("--previous", type=Path, help="trusted previous source root with bin/hematrain")
    p.add_argument("--grpo-adapter", type=Path, help="use matching GRPO rollouts with this SFT export")
    p.add_argument(
        "--micro-batch",
        type=int,
        choices=(1, 2, 4, 8, 16),
        help="one microbatch per rank on two workers",
    )
    p.add_argument("--timeout", type=int, default=1800, help="maximum seconds per implementation")
    args = p.parse_args()
    if min(args.steps, args.warmup, args.repeats, args.timeout) < 1:
        p.error("steps, warmup, repeats and timeout must be positive")
    if args.diagnostic and args.report.resolve() == args.diagnostic.resolve():
        p.error("failure diagnostics and accepted timings require separate files")
    for path in (args.report, args.diagnostic):
        if path is not None and (os.path.lexists(path) or not path.parent.is_dir()):
            p.error(f"choose a new filename in an existing directory: {path}")
    if args.workers == 2 and args.device != "cpu":
        p.error("two-worker paired benchmark requires CPU")
    if args.banking77 and (not args.model or args.workers != 2):
        p.error("--banking77 requires two workers and a pinned --model snapshot")
    if args.baseline != "trl" and (args.workers != 2 or args.device != "cpu" or not args.model):
        p.error("this reference requires two CPU workers and a pinned --model snapshot")
    if (args.baseline == "previous") != bool(args.previous):
        p.error("--baseline previous and --previous PATH must be supplied together")
    if args.grpo_adapter and not (args.previous and args.banking77):
        p.error("--grpo-adapter requires --baseline previous and --banking77")
    if args.micro_batch and args.workers != 2:
        p.error("--micro-batch requires two workers")
    if args.model:
        from benchmarks.pretrained import MODEL, REVISION, read_model

        args.model = args.model.resolve(strict=True)
        read_model(args.model)
    env = dict(
        os.environ,
        HEMATRAIN_PYTHON=sys.executable,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )
    if args.baseline == "deepspeed":
        if importlib.metadata.version("deepspeed") != "0.20.4":
            p.error("the ZeRO-2 comparison requires deepspeed==0.20.4")
        env["DS_ACCELERATOR"] = "cpu"
    if args.previous:
        args.previous = args.previous.resolve(strict=True)
        previous_env = dict(env, PYTHONPATH=str(args.previous))
        previous_version = installed_version(args.previous, previous_env)
    data = {"hematrain": [], args.baseline: []}
    dataset = None
    signature = None
    with tempfile.TemporaryDirectory(prefix="hematrain-bench-") as temp:
        root = Path(temp)
        job = json.loads(Path("examples/local.json").read_text())
        paired_workload = args.workers == 2 or args.model is not None
        job["cluster"].update(
            workers=args.workers,
            retries=0,
            global_batch=4 if paired_workload else 8,
            micro_batch=2 if paired_workload else 4,
            port=29905,
        )
        if args.micro_batch:
            job["cluster"].update(micro_batch=args.micro_batch, global_batch=2 * args.micro_batch)
        job["train"].update(
            steps=args.steps,
            data=temp,
            prefetch=2,
            device=args.device,
            lr=0.0005 if paired_workload else 0.001,
            targets=["q_proj", "v_proj"],
            checkpoint_every=args.steps + args.warmup + 1,
        )
        if args.model:
            job["train"]["model"] = str(args.model)
        if paired_workload:
            job["train"].update(seed=42, max_length=96)
        if args.grpo_adapter:
            args.grpo_adapter = args.grpo_adapter.resolve(strict=True)
            job["train"].update(
                mode="grpo",
                adapter=str(args.grpo_adapter),
                lr=0.00005,
                generations=4,
                temperature=1.25,
                policy_updates=2,
                max_new_tokens=4,
                beta=0.02,
            )
        # Ticket records are shared by both implementations. The original
        # single-device default retains its fixed-length copy workload.
        with (root / "train.jsonl").open("w") as out:
            if paired_workload:
                from benchmarks.pretrained import public_splits, records

                split = 1 if args.grpo_adapter else 0
                training = public_splits(args.banking77)[split] if args.banking77 else records(0)
                for record in training:
                    print(json.dumps(record), file=out)
            else:
                for i in range(1024):
                    text = f"{i:04d}" * 8
                    record = {
                        "prompt": f"Copy the following sequence exactly: {text}\n",
                        "response": text,
                    }
                    print(json.dumps(record), file=out)
        if args.banking77:
            from benchmarks import banking

            dataset = {
                "name": "PolyAI/BANKING77",
                "revision": banking.REVISION,
                "rows": banking.SIZES[split],
                "sha256": hashlib.sha256((root / "train.jsonl").read_bytes()).hexdigest(),
            }
        spec = root / "job.json"
        for trial in range(args.repeats):
            order = ["hematrain", args.baseline] if trial % 2 == 0 else [args.baseline, "hematrain"]
            for implementation in order:
                train = job["train"]
                train.update(output=str(root / f"{trial}-{implementation}"))
                if implementation == "hematrain" and args.prefix_sharing:
                    train["prefix_sharing"] = True
                else:
                    train.pop("prefix_sharing", None)
                if implementation == "hematrain":
                    train["benchmark_warmup"] = args.warmup
                else:
                    train.pop("benchmark_warmup", None)
                native = implementation in ("hematrain", "previous")
                train["steps"] = args.steps + args.warmup + 1 if native else args.steps
                spec.write_text(json.dumps(job))
                if args.workers == 2 and not native:
                    report = run_ddp(spec, args.warmup, env, args.timeout, args.baseline)
                elif implementation == "trl":
                    result = root / "trl.json"
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "benchmarks.trl_baseline",
                            spec,
                            "--report",
                            result,
                            "--warmup",
                            str(args.warmup),
                        ],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        check=True,
                        timeout=args.timeout,
                    )
                    report = json.loads(result.read_text())
                else:
                    previous = implementation == "previous"
                    launcher = args.previous / "bin/hematrain" if previous else args.launcher
                    events = launch_native(
                        [launcher, "run", spec],
                        cwd=args.previous if previous else None,
                        env=previous_env if previous else env,
                        timeout=args.timeout,
                    )
                    report = native_window(
                        events, job=job, warmup=args.warmup, steps=args.steps, previous=previous
                    )
                    if not previous:
                        if signature is not None and signature != report["worker"]:
                            raise RuntimeError("native runtime, data or model changed between trials")
                        signature = report["worker"]
                data[implementation].append(report)
            validate_pair(
                data["hematrain"][-1],
                data[args.baseline][-1],
                trial + 1,
                args.diagnostic,
                baseline=args.baseline,
                workload=dataset,
            )
            print(f"Verified pair {trial + 1} of {args.repeats}", flush=True)
    summary = medians(data)
    if args.device == "cuda":
        import torch

        hardware = torch.cuda.get_device_name(0)
    elif sys.platform == "darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    else:
        hardware = platform.processor() or platform.machine()
    metadata = {
        "hardware": hardware,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device": args.device,
        "threads": 1,
        "workers": args.workers,
        "model": MODEL if args.model else "tiny",
        "revision": REVISION if args.model else None,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft")
            + (
                ("trl" if args.baseline == "trl-shared" else args.baseline,)
                if args.baseline not in ("torch", "previous")
                else ()
            )
        },
    }
    if dataset:
        metadata["dataset"] = dataset
    metadata.update(
        worker_version=signature["runtime"],
        prefix_sharing=args.prefix_sharing,
        micro_batch=job["cluster"]["micro_batch"],
        mode=job["train"].get("mode", "sft"),
    )
    if args.previous:
        metadata["previous_version"] = previous_version
    if args.grpo_adapter:
        with (args.grpo_adapter / "adapter_model.safetensors").open("rb") as stream:
            metadata["initial_adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata["generation"] = {
            k: job["train"][k]
            for k in ("generations", "max_new_tokens", "temperature", "policy_updates", "beta", "lr")
        }
    write_new(
        args.report,
        {
            "environment": metadata,
            "median": summary,
            "runs": data,
            "paired": paired_rates(data, args.baseline),
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

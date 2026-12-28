"""Run the fixed DDP crossover on the first Blood placement, with no retries."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from hematrain.config import decode, validate
from hematrain.fleet import _stop_all, node_command

FRAME = b"HEMATRAIN_PAIR_V1 "


def sources(extra=()):
    """Bind the comparisons to the controller's benchmark code and worker package."""
    from hematrain import __file__ as worker

    from .crossover import worker_source_digest

    root = Path(__file__).parent
    files = (
        "__init__",
        "banking",
        "compare",
        "crossover",
        "fleet",
        "peer_launch",
        "pretrained",
        "remote_reference",
        "torch_baseline",
        "trl_baseline",
        *extra,
    )
    sha = hashlib.sha256()
    for name in files:
        sha.update(hashlib.sha256((root / f"{name}.py").read_bytes()).digest())
    return worker_source_digest(Path(worker).parent), sha.hexdigest()


def placement(args):
    from .crossover import peer_plan

    if not all(p and p.is_absolute() for p in (args.checkout, args.model, args.banking77)):
        raise ValueError("--cluster requires absolute remote --checkout, --model and --banking77 paths")
    if not 1 <= args.timeout <= 86400:
        raise ValueError("select a timeout in 1..86400 seconds")
    job = decode(args.cluster.read_text())
    output = subprocess.run(
        [args.launcher, "plan", args.cluster], capture_output=True, timeout=30, text=True
    )
    if output.returncode:
        raise ValueError(f"Blood rejected the benchmark placement: {output.stderr.strip()}")
    plan = decode(output.stdout)
    validate(job, plan)
    nodes = plan["nodes"]
    if (
        plan["attempt"] != 0
        or plan["workers"] != 1
        or plan["world"] != 2
        or any(n["host"] == "local" for n in nodes)
    ):
        raise ValueError("use two SSH hosts with one worker each")
    peer_plan([n["address"] for n in nodes], 0, plan["port"])
    return plan


def commands(args, plan, digests):
    """Keep the same SSH policy and interpreter selection as the fleet supervisor."""
    network = os.getenv("NCCL_NET", "Socket") if args.device == "cuda" else None
    if network not in (None, "Socket", "IB"):
        raise ValueError("use NCCL_NET=Socket or NCCL_NET=IB for managed CUDA trials")
    program = [
        "benchmarks.crossover",
        "--model",
        str(args.model),
        "--banking77",
        str(args.banking77),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--batch",
        str(args.batch),
        "--reference",
        args.reference,
        "--repeats",
        str(args.repeats),
    ]
    return ssh_commands(args, plan, digests, program, network=network)


def ssh_commands(args, plan, digests, program, *, network=None):
    nodes = plan["nodes"]
    result = []
    for i, node in enumerate(nodes):
        cmd = node_command(node["host"])
        if cmd[-3:] != ["-m", "hematrain.fleet", "node"] or cmd[0] != "ssh":
            raise ValueError("unexpected SSH transport")
        remote = [
            "timeout",
            "-k",
            "15s",
            f"{args.timeout}s",
            *(["env", f"NCCL_NET={network}"] if network else []),
            cmd[-4],
            "-u",
            "-m",
            *program,
            "--peers",
            *(n["address"] for n in nodes),
            "--port",
            str(plan["port"]),
            "--rank",
            str(i),
            "--report",
            "-",
            "--supervised",
            *digests,
        ]
        shell = "cd " + shlex.quote(str(args.checkout)) + " && exec " + shlex.join(remote)
        result.append([*cmd[:-4], shell])
    return result


def publish(result, rank):
    raw = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    msg = raw if not rank else hashlib.sha256(raw).hexdigest().encode()
    sys.stdout.buffer.write(b"\n" + FRAME + msg + b"\n")


def receipt(stream):
    stream.seek(0)
    frames = [line[len(FRAME) :] for line in stream if line.startswith(FRAME)]
    if len(frames) != 1:
        raise RuntimeError("missing or duplicate crossover result")
    return frames[0].strip()


def collect(commands, timeout):
    """Keep stdin open until both SSH children exit. Never retry failed timings."""
    deadline = time.monotonic() + timeout
    children = []
    with ExitStack() as stack:
        logs = [stack.enter_context(tempfile.TemporaryFile()) for _ in commands]
        try:
            for cmd, log in zip(commands, logs, strict=True):
                children.append(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log))
            while True:
                codes = [p.poll() for p in children]
                for rank, code in enumerate(codes):
                    if code:
                        raise RuntimeError(f"crossover rank {rank} exited {code}")
                if None not in codes:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("two-host crossover timed out")
                time.sleep(0.1)
        finally:
            _stop_all(children)
        raw, confirmation = map(receipt, logs)
    if hashlib.sha256(raw).hexdigest().encode() != confirmation:
        raise RuntimeError("crossover rank reports disagree")
    return decode(raw.decode())


def launch(args):
    from . import remote_reference
    from .crossover import check_device, verify_peers, verify_trials

    plan = placement(args)
    check_device(args.device, args.dtype, plan)
    digests = sources()
    if args.reference in remote_reference.BASELINES:
        return remote_reference.launch(args, plan, digests)
    data = collect(commands(args, plan, digests), args.timeout)
    verify_peers(data, args.batch, args.repeats, args.device, args.dtype, digests, args.reference)
    verify_trials(data, args.batch, args.reference, args.repeats)
    return data

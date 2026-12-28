"""Exercise cancellation and measurement validation without SSH access."""

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import crossover, peer_launch
from benchmarks.report import read


@pytest.fixture
def setup(tmp_path, monkeypatch):
    job = json.loads(Path("examples/cluster.json").read_text())
    c = job["cluster"]
    c.update(workers=1, micro_batch=2, global_batch=4)
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    args = SimpleNamespace(
        launcher=Path("bin/hematrain"),
        cluster=path,
        checkout=Path("/src/two 'words'"),
        timeout=120,
        model=Path("/test/model $(exit 12)"),
        banking77=Path("/test/data"),
        device="cpu",
        dtype="float32",
        repeats=6,
        reference="torch",
        batch=4,
    )
    plan = dict(
        protocol=2,
        attempt=0,
        nodes=c["nodes"][:2],
        workers=1,
        world=2,
        replica_workers=1,
        replicas=2,
        master=c["nodes"][0]["address"],
        port=c["port"],
        micro_batch=2,
        accumulate=1,
        global_batch=4,
    )

    def fake_plan(cmd, **kwargs):
        assert cmd == [args.launcher, "plan", args.cluster]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(plan))

    monkeypatch.setattr(subprocess, "run", fake_plan)
    return args, plan


def test_ssh_uses_blood_nodes_and_literal_paths(monkeypatch, setup):
    args, plan = setup
    monkeypatch.setenv("HEMATRAIN_REMOTE_PYTHON", "/opt/trainer/python")
    monkeypatch.setenv("NCCL_NET", "Socket")
    args.device, args.batch = "cuda", 8
    commands = peer_launch.commands(args, peer_launch.placement(args), peer_launch.sources())
    assert len(commands) == 2
    for rank, cmd in enumerate(commands):
        assert cmd[0] == "ssh" and "-oStrictHostKeyChecking=yes" in cmd
        assert cmd[-2] == plan["nodes"][rank]["host"]
        remote = shlex.split(cmd[-1])
        assert remote[:4] == ["cd", str(args.checkout), "&&", "exec"]
        assert remote[4:11] == [
            "timeout",
            "-k",
            "15s",
            "120s",
            "env",
            "NCCL_NET=Socket",
            "/opt/trainer/python",
        ]
        for flag, expected in (("--model", str(args.model)), ("--rank", str(rank)), ("--batch", "8")):
            assert remote[remote.index(flag) + 1] == expected
        i = remote.index("--peers")
        assert remote[i + 1 : i + 3] == [n["address"] for n in plan["nodes"]]
    monkeypatch.setenv("NCCL_NET", "other")
    with pytest.raises(ValueError, match="NCCL_NET"):
        peer_launch.commands(args, plan, peer_launch.sources())


def test_reject_foreign_placement_and_relative_paths(setup):
    args, plan = setup
    plan["nodes"][1]["host"] = "other"
    with pytest.raises(ValueError, match="unauthorized"):
        peer_launch.placement(args)
    args.checkout = Path("relative")
    with pytest.raises(ValueError, match="absolute"):
        peer_launch.placement(args)


def child(script):
    return [sys.executable, "-S", "-c", script]


def test_both_ssh_results_required():
    raw = b'{"ok":true}'
    digest = hashlib.sha256(raw).hexdigest().encode()
    frame = peer_launch.FRAME

    def emit(line):
        return child(f"import sys;print('noise', flush=True);sys.stdout.buffer.write({line!r})")

    pair = [emit(frame + raw), emit(frame + digest)]
    assert peer_launch.collect(pair, 20) == {"ok": True}
    with pytest.raises(RuntimeError, match="disagree"):
        peer_launch.collect([pair[0], emit(frame + b"0")], 20)
    with pytest.raises(RuntimeError, match="duplicate"):
        peer_launch.collect([pair[0], emit((frame + digest + b"\n") * 2)], 20)


@pytest.mark.parametrize("fail", [False, True])
def test_deadline_or_failed_peer_cancels_both(monkeypatch, fail):
    children = []
    popen = subprocess.Popen

    def record(*args, **kwargs):
        children.append(popen(*args, **kwargs))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", record)
    wait = child("import sys; sys.stdin.read()")
    with pytest.raises(RuntimeError if fail else TimeoutError, match="rank 1" if fail else "timed out"):
        peer_launch.collect([wait, child("raise SystemExit(4)") if fail else wait], 20 if fail else 0.1)
    assert len(children) == 2 and all(p.poll() is not None and p.stdin.closed for p in children)


def test_controller_rechecks_raw_work_before_writing(monkeypatch, tmp_path, setup):
    args, _ = setup
    data = read("rc2/crossover-4")
    for runs in data["runs"].values():
        for record in runs:
            record["process_seconds"] = list(record["step_seconds"])
    worker, bench = peer_launch.sources()
    data["environment"].update(
        platform="Linux-arm64",
        hosts=2,
        boot_digests=["1" * 64, "2" * 64],
        dtype="float32",
        backend="gloo",
        accelerator=None,
        worker_source_sha256=worker,
        benchmark_source_sha256=bench,
    )
    data["environment"]["settings_sha256"] = crossover.settings_digest(data["environment"], "torch", 6)
    data["adapter_checks"] = [dict(elements=460800, relative_l2=1e-5, max_abs=1e-6) for _ in range(6)]
    monkeypatch.setattr(peer_launch, "collect", lambda *a: data)
    assert peer_launch.launch(args) == data
    cpu = data["runs"]["torch"][1]["process_seconds"]
    saved = cpu.pop()
    with pytest.raises(ValueError, match="process time"):
        peer_launch.launch(args)
    cpu.append(saved)
    data["environment"]["benchmark_source_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="sources"):
        peer_launch.launch(args)
    data["environment"]["benchmark_source_sha256"] = bench
    data["adapter_checks"][0]["relative_l2"] = 0.01
    with pytest.raises(ValueError, match="adapter"):
        peer_launch.launch(args)
    data["adapter_checks"][0]["relative_l2"] = 1e-5
    data["runs"]["torch"][0]["losses"][1] += 1
    with pytest.raises(RuntimeError):
        peer_launch.launch(args)
    report = tmp_path / "bad.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmarks.crossover",
            "--cluster",
            str(args.cluster),
            "--checkout",
            str(args.checkout),
            "--model",
            str(args.model),
            "--banking77",
            str(args.banking77),
            "--report",
            str(report),
        ],
    )
    with pytest.raises(SystemExit):
        crossover.main()
    assert not report.exists()


@pytest.mark.parametrize("baseline", ["ddp", "trl", "deepspeed"])
def test_full_loop_controls_are_counterbalanced_and_checked(setup, tmp_path, monkeypatch, baseline):
    from copy import deepcopy

    from benchmarks import remote_reference as remote
    from benchmarks.report import LAB_RUNTIME

    args, plan = setup
    args.batch = 8
    args.reference = baseline
    args.repeats = 2
    args.diagnostic = tmp_path / "rejected.json"
    args.cluster.write_text(
        json.dumps(
            dict(
                cluster=json.loads(args.cluster.read_bytes())["cluster"],
                train=dict(data="/sft", output="/shared/original", steps=144),
            )
        )
    )
    name = remote.BASELINES[baseline]
    trial = read("rc2/sft-b8-" + {"ddp": "pytorch", "trl": "trl", "deepspeed": "zero"}[baseline])
    worker, benchmark = peer_launch.sources()
    extra = {k: v for k, v in remote.PINS.items() if k == name or name == "trl" and k == "datasets"}
    env = dict(
        trial["environment"],
        platform="Linux-arm64",
        hosts=2,
        runtime="0.1.0rc2",
        torch=LAB_RUNTIME["torch"],
        versions={**LAB_RUNTIME["dependencies"], **extra},
        boot_digests=["1" * 64, "2" * 64],
        dtype="float32",
        backend="gloo",
        accelerator=None,
        worker_source_sha256=worker,
        benchmark_source_sha256=benchmark,
        seed=42,
        global_batch=8,
    )
    env["settings_sha256"] = crossover.settings_digest(env, args.reference, args.repeats)
    native = trial["runs"]["hematrain"][0]
    native["worker"]["workload"] = remote.workload(env)
    native["boot_digests"] = env["boot_digests"].copy()
    ref = trial["runs"][name][0]
    ranks = [dict(ref, rank=rank) for rank in range(2)]
    order, destinations = [], set()

    def run(cmd, **kw):
        job = json.loads(cmd[2].read_bytes())
        cfg, layout = job["train"], job["cluster"]
        assert layout["nodes"] == plan["nodes"] and layout["retries"] == 0
        assert layout["min_nodes"] == 2 and layout["micro_batch"] == 4
        assert cfg["steps"] == cfg["checkpoint_every"] == 25
        assert cfg["benchmark_warmup"] == 4 and cfg["prefix_sharing"]
        assert cfg["output"].startswith("/shared/original-bench-")
        assert cfg["output"] not in destinations
        destinations.add(cfg["output"])
        order.append("native")
        return [dict(event="guest_boot", threads=1, source=worker)] * 2

    def reference(cmd, timeout):
        order.append(name)
        return dict(environment=deepcopy(env), ranks=deepcopy(ranks))

    monkeypatch.setattr(remote, "launch_native", run)
    monkeypatch.setattr(remote, "measured", lambda *a: (deepcopy(native), native["worker"]))
    monkeypatch.setattr(peer_launch, "collect", reference)
    report = peer_launch.launch(args)
    assert order == ["native", name, name, "native"]
    assert len(report["ranks"]) == 2 and len(report["paired"]["ratios"]) == 2
    boots = native.pop("boot_digests")
    with pytest.raises(ValueError, match="guest_boot"):
        peer_launch.launch(args)
    native["boot_digests"] = boots
    native["boot_digests"][1] = "3" * 64
    with pytest.raises(ValueError, match="boot"):
        peer_launch.launch(args)
    native["boot_digests"] = env["boot_digests"]
    expected = native["worker"]["workload"]
    native["worker"]["workload"] = "5" * 64
    with pytest.raises(ValueError, match="pinned"):
        peer_launch.launch(args)
    native["worker"]["workload"] = expected
    ranks[0]["warmup_losses"][0] += 0.2
    with pytest.raises(RuntimeError, match="mismatch"):
        peer_launch.launch(args)
    rejected = json.loads(args.diagnostic.read_bytes())
    assert rejected["mismatched_steps"] == [1]
    assert rejected["environment"] == env and "seconds" not in args.diagnostic.read_text()


def test_reference_refuses_bad_rank_even_if_it_was_not_the_slowest():
    from benchmarks.remote_reference import checked_result

    row = read("rc2/sft-zero")["runs"]["deepspeed"][0]
    rows = [dict(row, rank=0, seconds=-1.0), dict(row, rank=1)]
    with pytest.raises(ValueError, match="rank"):
        checked_result(rows, "deepspeed", 4)

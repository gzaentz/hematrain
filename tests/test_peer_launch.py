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
        settings_sha256="3" * 64,
    )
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

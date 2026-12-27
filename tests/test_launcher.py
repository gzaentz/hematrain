"""Native protocol and release tests."""

import json
import subprocess
from pathlib import Path

import pytest

from hematrain.config import Train, decode, validate
from hematrain.data import DataError, JsonlDataset
from hematrain.fleet import node_command

BIN = Path("bin/hematrain").resolve()
native = pytest.mark.skipif(not BIN.exists(), reason="build the Blood CLI with make build")


def job():
    return decode(Path("examples/local.json").read_text())


def plan(spec, tmp_path, mode="plan"):
    path = tmp_path / "job with spaces.json"
    path.write_text(json.dumps(spec))
    return subprocess.run([BIN, mode, path], capture_output=True, text=True, timeout=10)


@native
def test_offline_plan(tmp_path):
    spec = job()
    p = plan(spec, tmp_path)
    assert p.returncode == 0, p.stderr
    placement = decode(p.stdout)
    assert placement["world"] == 2 and placement["accumulate"] == 2
    assert validate(spec, placement).mode == "sft"
    for key, value in (
        ("workers", 0),
        ("port", 65535),
        ("min_nodes", 0),
        ("global_batch", 3),
        ("workers", 2**62),
        ("retries", 255),
    ):
        bad = job()
        bad["cluster"][key] = value
        assert plan(bad, tmp_path).returncode == 2


@native
def test_drill_spare_then_shrink(tmp_path):
    spec = job()
    nodes = [{"host": f"node{i}", "address": f"10.0.0.{i}"} for i in range(1, 4)]
    spec["cluster"].update(nodes=nodes, target_nodes=2)
    p = plan(spec, tmp_path, "drill")
    assert p.returncode == 0
    plans = [decode(line) for line in p.stdout.splitlines()]
    assert [v["nodes"] for v in plans] == [nodes[:2], nodes[1:], nodes[2:]]
    assert [v["world"] for v in plans] == [4, 4, 2]
    assert [v["accumulate"] for v in plans] == [1, 1, 2]


@native
def test_never_retry_permanent_error(tmp_path, monkeypatch):
    child = tmp_path / "python replacement"
    child.write_text("#!/bin/sh\necho called\nexit 2\n")
    child.chmod(0o700)
    monkeypatch.setenv("HEMATRAIN_PYTHON", str(child))
    p = plan(job(), tmp_path, "run")
    assert p.returncode == 2
    assert p.stdout == "called\n"


@native
def test_native_index_matches_python_across_chunk_boundaries(tmp_path):
    rows = [json.dumps({"text": "café" * i}, ensure_ascii=False) for i in (1, 100000, 2)]
    (tmp_path / "shard").write_bytes(("\r\n".join(rows)).encode())
    with (
        JsonlDataset(tmp_path, ["shard"], indexer=str(BIN)) as fast,
        JsonlDataset(tmp_path, ["shard"]) as reference,
    ):
        assert len(fast) == len(rows)
        assert fast.fingerprint == reference.fingerprint
        assert list(fast) == list(reference)
    for invalid in (b"\n", b"{}\n \r\n", b" " * 300000, b"x" * (2**23 + 1)):
        (tmp_path / "shard").write_bytes(invalid)
        with pytest.raises(DataError):
            JsonlDataset(tmp_path, ["shard"], indexer=str(BIN))


def test_ssh_argv(monkeypatch):
    monkeypatch.setenv("HEMATRAIN_REMOTE_PYTHON", "/venv/python3")
    cmd = node_command("user@host")
    assert cmd[-5:] == ["user@host", "/venv/python3", "-m", "hematrain.fleet", "node"]
    assert "-oStrictHostKeyChecking=yes" in cmd
    assert "-oForwardAgent=no" in cmd
    monkeypatch.setenv("HEMATRAIN_REMOTE_PYTHON", "/foo; exit")
    with pytest.raises(ValueError):
        node_command("trainer@compute")


@native
def test_ssh_rejects_bad_target_and_relpaths(tmp_path):
    spec = job()
    spec["cluster"]["nodes"][0]["host"] = "remote"
    spec["cluster"]["nodes"][0]["address"] = "10.1.0.5"
    p = decode(plan(spec, tmp_path).stdout)
    with pytest.raises(ValueError, match="absolute"):
        validate(spec, p)
    for bad in ("name with spaces", "node;true", "a\nb", "$(cmd)", "-bad", "x@y@z"):
        spec["cluster"]["nodes"][0]["host"] = bad
        with pytest.raises(ValueError):
            validate(spec, p)


def test_bad_jobs_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        decode('{"train":{},"train":{}}')
    for key, value in (
        ("steps", True),
        ("lr", float("nan")),
        ("mode", "ppo"),
        ("targets", []),
        ("shards", ["../outside"]),
        ("prefetch", 99999),
        ("beta", 0.1),
        ("activation_checkpointing", 1),
        ("temperature", 0),
        ("strategy", "shardx"),
    ):
        with pytest.raises(ValueError):
            Train.parse({**job()["train"], key: value})


@native
def test_qualify_uses_drill_and_fails_on_bad_spare(tmp_path, monkeypatch):
    spec = job()
    spec["cluster"].update(
        nodes=[{"host": f"node{i}", "address": f"10.0.0.{i}"} for i in range(1, 4)],
        target_nodes=2,
    )
    expected = plan(spec, tmp_path, "drill")
    child = tmp_path / "python"
    child.write_text('#!/bin/sh\n[ "$3" = qualify ] || exit 1\nprintf "%s\\n" "$5"\n')
    child.chmod(0o700)
    monkeypatch.setenv("HEMATRAIN_PYTHON", str(child))
    result = plan(spec, tmp_path, "qualify")
    assert result.returncode == 0 and result.stdout == expected.stdout
    child.write_text(child.read_text() + 'case "$5" in *\'"attempt":1\'*) exit 20;; esac\n')
    result = plan(spec, tmp_path, "qualify")
    assert result.returncode == 20
    assert len(result.stdout.splitlines()) == 2


@native
def test_occupied_rendezvous_port_uses_next_reserved_port(tmp_path, monkeypatch):
    import socket
    import sys

    monkeypatch.setenv("HEMATRAIN_PYTHON", sys.executable)
    spec = job()
    # Keep the first port occupied throughout both launches. A single worker
    # avoids connecting a second rank to the deliberately unrelated listener.
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        if port == 65535:
            pytest.skip("OS assigned the last possible port")
        spec["cluster"].update(workers=1, retries=1, port=port)
        task = tmp_path / "probe.json"
        task.write_text(json.dumps(spec))
        run = subprocess.run([BIN, "probe", task], capture_output=True, text=True, timeout=90)
        assert run.returncode == 0, run.stderr
        assert f"rendezvous port {port} is occupied" in run.stderr
        plans = [
            json.loads(line[10:]) for line in run.stderr.splitlines() if line.startswith("placement ")
        ]
        assert [item["port"] for item in plans] == [port, port + 1]
        assert (
            len([line for line in run.stdout.splitlines() if line.startswith('{"event":"probe"')]) == 4
        )


@native
@pytest.mark.parametrize(
    "spare,minimum,expected", [(True, 2, ["n0", "n2"]), (False, 1, ["n0"]), (False, 2, ["n0", "n1"])]
)
def test_watchdog_evicts_only_repeated_remote_stalls_with_a_fallback(
    tmp_path, monkeypatch, spare, minimum, expected
):
    spec = job()
    spec["cluster"].update(
        nodes=[{"host": f"n{i}", "address": f"10.20.0.{i + 1}"} for i in range(3 if spare else 2)],
        target_nodes=2,
        min_nodes=minimum,
    )
    child = tmp_path / "watchdog"
    child.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$5\"\n"
        'case "$5" in *\'"attempt":2,\'*) exit 0 ;; *) exit 97 ;; esac\n'
    )
    child.chmod(0o700)
    monkeypatch.setenv("HEMATRAIN_PYTHON", str(child))
    result = plan(spec, tmp_path, "run")
    assert result.returncode == 0, result.stderr
    layouts = [json.loads(line) for line in result.stdout.splitlines()]
    assert [[n["host"] for n in p["nodes"]] for p in layouts] == [["n0", "n1"], ["n0", "n1"], expected]
    assert all(p["world"] * p["micro_batch"] * p["accumulate"] == 4 for p in layouts)

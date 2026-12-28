"""Subprocess tests for progress watchdogs and transport classification."""

import json
import os
import subprocess
import sys

import pytest

from hematrain import fleet
from hematrain.progress import pulse


def test_ssh_command_is_strict(monkeypatch):
    monkeypatch.delenv("HEMATRAIN_REMOTE_PYTHON", raising=False)
    command = fleet.node_command("trainer@gpu-1")
    assert command[0] == "ssh"
    assert "-oStrictHostKeyChecking=yes" in command
    assert "-oForwardAgent=no" in command
    for host in ("-oProxyCommand=bad", "host;id", "a b", "a\nb"):
        with pytest.raises(ValueError, match="host"):
            fleet.node_command(host)
    monkeypatch.setenv("HEMATRAIN_REMOTE_PYTHON", "/usr/bin/python3;id")
    with pytest.raises(ValueError, match="REMOTE_PYTHON"):
        fleet.node_command("gpu")


def test_progress_frames_are_split_without_losing_logs():
    frame = fleet._PROGRESS
    for split in range(len(frame) + 1):
        out1, n1, pending = fleet._split_progress(b"", b"before" + frame[:split])
        out2, n2, pending = fleet._split_progress(pending, frame[split:] + b"after")
        assert out1 + out2 + pending == b"beforeafter"
        assert n1 + n2 == 1
    assert fleet._split_progress(b"", b"ordinary stderr") == (b"ordinary stderr", 0, b"")


def test_pulse_writes_only_to_supplied_descriptor(monkeypatch):
    monkeypatch.delenv("HEMATRAIN_PROGRESS_FD", raising=False)
    pulse()
    read_fd, write_fd = os.pipe()
    try:
        monkeypatch.setenv("HEMATRAIN_PROGRESS_FD", str(write_fd))
        pulse()
        assert os.read(read_fd, 1) == b"\x01"
    finally:
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (2, 2),
        (20, 20),
        (fleet.STALLED, fleet.WATCHDOG + 3),
        (255, 35),
        (129, 35),
        (137, 35),
        (143, 35),
        (-9, 35),
        (1, 2),
        (126, 2),
        (127, 2),
    ],
)
def test_ssh_loss_evicts_only_failed_slot(status, expected):
    assert fleet._node_failure(status, 3, "gpu") == expected
    if status not in (2, 20):
        assert fleet._node_failure(status, 3, "local") == fleet.RETRY


# This runs the actual supervisor with lightweight child processes, without
# importing PyTorch, connecting to SSH, or requiring GPUs.
NODE_SCRIPT = r'''
import os, subprocess, sys
from types import SimpleNamespace
from hematrain import fleet
fleet.validate = lambda *_: SimpleNamespace(timeout_seconds=3)
original = subprocess.Popen
worker = r"""
import os, signal, sys, time
frame = __import__('json').loads(sys.stdin.buffer.readline())
rank = frame['local_rank']
if frame['job']['case'] == 'silent':
    sys.exit(0)
os.write(int(os.environ['HEMATRAIN_PROGRESS_FD']), b'\x01')
print(os.getpid(), flush=True)
if frame['job']['case'] == 'success':
    sys.exit(0)
if frame['job']['case'] == 'signal':
    os.kill(os.getpid(), signal.SIGTERM)
if frame['job']['case'] == 'stop' and rank == 1:
    os.kill(os.getpid(), signal.SIGSTOP)
if rank == 0:
    while True:
        os.write(int(os.environ['HEMATRAIN_PROGRESS_FD']), b'\x01')
        time.sleep(.1)
time.sleep(30)
"""
def spawn(command, *args, **kwargs):
    return original([sys.executable, "-c", worker], *args, **kwargs)
fleet.subprocess.Popen = spawn
sys.exit(fleet._supervise(fleet.read_frame(), node=True))
'''


def run_node(case):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen(
        [sys.executable, "-c", NODE_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        message = {"mode": "run", "job": {"case": case}, "plan": {"workers": 2}}
        proc.stdin.write(json.dumps(message).encode() + b"\n")
        proc.stdin.flush()
        # The control pipe must remain open until the supervisor exits.
        proc.wait(timeout=20)
        return proc.returncode, proc.stdout.read(), proc.stderr.read()
    finally:
        proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
        proc.stdout.close()
        proc.stderr.close()


def test_stalled_rank_is_identified_while_another_rank_progresses():
    status, stdout, stderr = run_node("stall")
    assert status == fleet.STALLED
    assert b"worker 1 made no progress" in stderr
    pids = [int(line) for line in stdout.splitlines()]
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_stopped_worker_is_killed_when_it_cannot_respond_to_termination():
    status, stdout, stderr = run_node("stop")
    assert status == fleet.STALLED
    assert b"worker 1 made no progress" in stderr
    for pid in (int(line) for line in stdout.splitlines()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_worker_signal_retries_and_stops_other_workers():
    status, _, stderr = run_node("signal")
    assert status == fleet.RETRY
    assert b"exited -15" in stderr


def test_worker_must_report_progress_before_success():
    status, _, stderr = run_node("silent")
    assert status == fleet.RETRY
    assert b"exited without progress" in stderr
    status, _, _ = run_node("success")
    assert status == 0


ROOT_SCRIPT = r"""
import os, signal, subprocess, sys
from types import SimpleNamespace
from hematrain import fleet
fleet.validate = lambda *_: SimpleNamespace(timeout_seconds=1)
mode = sys.argv[1]
remote = "import sys,os,signal; sys.stdin.buffer.readline(); os.kill(os.getpid(),signal.SIGTERM)"
if mode == "silent":
    remote = "import sys; sys.stdin.buffer.readline()"
elif mode == "hang":
    remote = "import sys,time; sys.stdin.buffer.readline(); time.sleep(30)"
elif mode == "success":
    remote = "import sys,os; sys.stdin.buffer.readline(); os.write(2," + repr(fleet._PROGRESS) + ")"
    if len(sys.argv) > 2:
        remote += "; sys.exit(1)"
fleet.node_command = lambda host: [sys.executable, "-c", remote]
payload = {"mode": "run", "job": {}, "plan": {"nodes": [{"host": "gpu"}]}}
if mode == "missing":
    # Isolated Python with no site packages, just like an unprovisioned host.
    fleet.node_command = lambda _: [sys.executable, "-I", "-S", "-m", "hematrain.fleet", "node"]
    payload["job"] = {"data": "x" * int(sys.argv[2])}
sys.exit(fleet._supervise(payload, node=False))
"""


@pytest.mark.parametrize("size", [0, 512 * 1024])
def test_missing_remote_package_stops_even_if_launch_pipe_breaks(size):
    result = subprocess.run(
        [sys.executable, "-c", ROOT_SCRIPT, "missing", str(size)],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2, result.stderr
    assert b"No module named 'hematrain'" in result.stderr


def test_started_node_control_loss_still_evicts_slot():
    result = subprocess.run(
        [sys.executable, "-c", ROOT_SCRIPT, "success", "disconnect"],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == fleet.TRANSPORT, result.stderr


def test_remote_supervisor_signal_evicts_slot():
    result = subprocess.run(
        [sys.executable, "-c", ROOT_SCRIPT, "signal"],
        check=False,
        capture_output=True,
        timeout=10,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    assert result.returncode == fleet.TRANSPORT
    assert b"exited -15" in result.stderr


@pytest.mark.parametrize(("mode", "status"), [("silent", fleet.TRANSPORT), ("success", 0)])
def test_remote_must_report_progress_before_success(mode, status):
    result = subprocess.run(
        [sys.executable, "-c", ROOT_SCRIPT, mode],
        check=False,
        capture_output=True,
        timeout=10,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    assert result.returncode == status


def test_unresponsive_remote_supervisor_is_evicted():
    result = subprocess.run(
        [sys.executable, "-c", ROOT_SCRIPT, "hang"],
        check=False,
        capture_output=True,
        timeout=20,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    assert result.returncode == fleet.TRANSPORT
    assert b"node 0 made no progress" in result.stderr

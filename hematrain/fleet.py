"""Thin exec/SSH transport and progress watchdog for a Blood placement."""

from __future__ import annotations

import json
import os
import re
import selectors
import subprocess
import sys
import time

from .config import _HOST, decode, validate

TRANSPORT = 32
RETRY = 20
STALLED = 21
WATCHDOG = 96
# A single atomic stderr write from the node supervisor, never from a worker.
# Worker stderr is relayed unchanged except for this reserved control frame.
_PROGRESS = b"\x1eHEMATRAIN_PROGRESS_V1\x1f"
_PROGRESS_ENV = "HEMATRAIN_PROGRESS_FD"


def node_command(host: str) -> list[str]:
    if not isinstance(host, str) or not _HOST.fullmatch(host):
        raise ValueError("invalid SSH host")
    if host == "local":
        return [sys.executable, "-m", "hematrain.fleet", "node"]
    python = os.environ.get("HEMATRAIN_REMOTE_PYTHON", "python3")
    if python != "python3" and not re.fullmatch(r"/[A-Za-z0-9_+./-]+", python):
        raise ValueError("HEMATRAIN_REMOTE_PYTHON must be an absolute path without shell syntax")
    # No job data is interpolated into the remote shell command.
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=5",
        "-oServerAliveCountMax=3",
        "--",
        host,
        python,
        "-m",
        "hematrain.fleet",
        "node",
    ]


def _stop_all(children: list[subprocess.Popen]) -> None:
    """Cancel the whole gang together, with bounded waits."""
    for child in children:
        if child.stdin is not None:
            try:
                child.stdin.close()
            except OSError:
                pass
    for action, seconds in ((None, 1.0), ("terminate", 2.0), ("kill", 1.0)):
        running = [child for child in children if child.poll() is None]
        if not running:
            return
        if action:
            for child in running:
                try:
                    getattr(child, action)()
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and any(child.poll() is None for child in running):
            time.sleep(0.02)


def _send(child: subprocess.Popen, message: dict, timeout: int, *, control: bool) -> bool:
    encoded = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(encoded) > 2**20:
        raise ValueError("launch frame exceeds 1 MiB")
    # Nonblocking writes keep startup bounded even if the child never reads.
    fd = child.stdin.fileno()
    os.set_blocking(fd, False)
    deadline = time.monotonic() + timeout
    parent = os.getppid()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_WRITE, "write")
        if control:
            selector.register(sys.stdin.fileno(), selectors.EVENT_READ, "control")
        view = memoryview(encoded)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or os.getppid() != parent:
                return False
            events = selector.select(min(remaining, 0.1))
            if any(key.data == "control" for key, _ in events):
                return False
            if not any(key.data == "write" for key, _ in events):
                continue
            try:
                sent = os.write(fd, view[:4096])
            except BlockingIOError:
                continue
            except BrokenPipeError:
                return False
            if not sent:
                return False
            view = view[sent:]
    return True


def _split_progress(pending: bytes, chunk: bytes) -> tuple[bytes, int, bytes]:
    """Remove complete control frames, retaining a possible split prefix."""
    data = pending + chunk
    visible = bytearray()
    count = 0
    while True:
        index = data.find(_PROGRESS)
        if index < 0:
            break
        visible.extend(data[:index])
        data = data[index + len(_PROGRESS) :]
        count += 1
    keep = min(len(data), len(_PROGRESS) - 1)
    while keep and not data.endswith(_PROGRESS[:keep]):
        keep -= 1
    if keep:
        visible.extend(data[:-keep])
        return bytes(visible), count, data[-keep:]
    visible.extend(data)
    return bytes(visible), count, b""


def _stderr(data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            sent = os.write(2, view)
        except InterruptedError:
            continue
        if not sent:
            return
        view = view[sent:]


def _node_failure(status: int, index: int, host: str, *, started: bool = False) -> int:
    if status == 2:
        return 2  # Explicit permanent configuration or training error.
    if status == RETRY:
        return RETRY
    if host == "local":
        return RETRY
    if status == STALLED:
        # A blocked collective can look like a slow machine. Let the Blood
        # planner distinguish a recurring host timeout from a lost transport.
        return WATCHDOG + index
    # SSH reports transport failures as 255 and remote signal deaths as
    # 128 + signal. Python exits 1 if it cannot import the node runtime.
    # After a progress frame, 1 can instead mean the control pipe closed.
    if status in (126, 127) or (status == 1 and not started):
        return 2
    return TRANSPORT + index


def _supervise(payload: dict, *, node: bool) -> int:
    plan = payload["plan"]
    cfg = validate(payload["job"], plan)
    if payload["mode"] not in ("run", "probe", "qualify"):
        raise ValueError("unknown command")
    parent = os.getppid()
    count = plan["workers"] if node else len(plan["nodes"])
    launched: list[subprocess.Popen] = []
    children: dict[int, subprocess.Popen] = {}
    seen: dict[int, float] = {}
    pending: dict[int, bytes] = {}
    progress_fds: set[int] = set()
    channels: set[int] = set()
    reported: set[int] = set()

    with selectors.DefaultSelector() as selector:
        try:
            if node:
                selector.register(sys.stdin.fileno(), selectors.EVENT_READ, ("control", -1))
            for index in range(count):
                if node:
                    read_fd, write_fd = os.pipe()
                    os.set_blocking(read_fd, False)
                    os.set_blocking(write_fd, False)
                    env = dict(os.environ, **{_PROGRESS_ENV: str(write_fd)})
                    try:
                        child = subprocess.Popen(
                            [sys.executable, "-m", "hematrain.worker"],
                            stdin=subprocess.PIPE,
                            bufsize=0,
                            pass_fds=(write_fd,),
                            env=env,
                        )
                    except BaseException:
                        os.close(read_fd)
                        raise
                    finally:
                        os.close(write_fd)
                    progress_fds.add(read_fd)
                    channels.add(index)
                    selector.register(read_fd, selectors.EVENT_READ, ("progress", index))
                    message = {**payload, "local_rank": index}
                else:
                    host = plan["nodes"][index]["host"]
                    child = subprocess.Popen(
                        node_command(host), stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
                    )
                    os.set_blocking(child.stderr.fileno(), False)
                    selector.register(child.stderr, selectors.EVENT_READ, ("stderr", index))
                    pending[index] = b""
                    channels.add(index)
                    message = {**payload, "slot": index}
                launched.append(child)
                children[index] = child
                seen[index] = time.monotonic()
                if not _send(child, message, cfg.timeout_seconds, control=node):
                    if node:
                        return RETRY
                    # A missing runtime can close stdin before a long frame
                    # fits. Preserve its exit status even on a broken pipe.
                    try:
                        status = child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        status = 255
                    # The nonblocking pipe may already contain the setup error.
                    diagnostic = child.stderr.read(65536)
                    if diagnostic:
                        _stderr(diagnostic)
                    print(f"node {index} failed during launch (status {status})", file=sys.stderr)
                    return _node_failure(status or 255, index, plan["nodes"][index]["host"])

            while children:
                if os.getppid() != parent:
                    return 1
                progressed = False
                for key, _ in selector.select(0.05):
                    kind, index = key.data
                    if kind == "control":
                        return 1  # EOF or an unexpected second frame.
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if kind == "progress":
                        if chunk:
                            seen[index] = time.monotonic()
                            reported.add(index)
                            progressed = True
                        else:
                            selector.unregister(key.fd)
                            progress_fds.discard(key.fd)
                            channels.discard(index)
                            os.close(key.fd)
                    else:
                        visible, frames, rest = _split_progress(pending[index], chunk)
                        pending[index] = rest
                        if visible:
                            _stderr(visible)
                        if frames:
                            seen[index] = time.monotonic()
                            reported.add(index)
                        if not chunk:
                            if rest:
                                _stderr(rest)
                            pending[index] = b""
                            selector.unregister(key.fileobj)
                            channels.discard(index)
                            key.fileobj.close()
                if node and progressed:
                    _stderr(_PROGRESS)
                for index, child in list(children.items()):
                    status = child.poll()
                    if status is not None:
                        # Drain before judging success or an ambiguous Python exit.
                        # A short-lived child may exit before its last frame is read.
                        if (status == 0 or (not node and status == 1)) and index in channels:
                            if time.monotonic() - seen[index] <= cfg.timeout_seconds + 5:
                                continue
                            return (
                                RETRY
                                if node
                                else _node_failure(255, index, plan["nodes"][index]["host"])
                            )
                        del children[index]
                        if status == 0 and index in reported:
                            continue
                        if status == 0:
                            print(
                                f"{'worker' if node else 'node'} {index} exited without progress",
                                file=sys.stderr,
                            )
                            return (
                                RETRY
                                if node
                                else _node_failure(255, index, plan["nodes"][index]["host"])
                            )
                        print(f"{'worker' if node else 'node'} {index} exited {status}", file=sys.stderr)
                        if node:
                            return 2 if status == 2 else RETRY
                        return _node_failure(
                            status, index, plan["nodes"][index]["host"], started=index in reported
                        )
                    # Allow the node supervisor time to cancel its workers
                    # before the controller declares that node unreachable.
                    limit = cfg.timeout_seconds + (0 if node else 5)
                    if time.monotonic() - seen[index] > limit:
                        print(
                            f"{'worker' if node else 'node'} {index} made no progress for {limit}s",
                            file=sys.stderr,
                        )
                        if node:
                            return STALLED
                        return _node_failure(255, index, plan["nodes"][index]["host"])
            return 0
        finally:
            _stop_all(launched)
            for fd in progress_fds:
                os.close(fd)
            if not node:
                for child in launched:
                    if child.stderr is not None:
                        child.stderr.close()


def read_frame() -> dict:
    frame = sys.stdin.buffer.readline(2**20 + 1)
    if not frame.endswith(b"\n") or len(frame) > 2**20:
        raise ValueError("invalid launch frame")
    return decode(frame.decode("utf-8"))


def main() -> int:
    import signal

    def cancel(signum, _):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, cancel)
    try:
        if sys.argv[1:] == ["node"]:
            return _supervise(read_frame(), node=True)
        mode, job, plan, indexer = sys.argv[1:]
        os.environ["HEMATRAIN_INDEXER"] = indexer
        return _supervise({"mode": mode, "job": decode(job), "plan": decode(plan)}, node=False)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"launch error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

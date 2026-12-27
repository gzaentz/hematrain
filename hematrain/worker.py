"""Rank entry point. Keep the control pipe open until the rank exits."""

from __future__ import annotations

import errno
import os
import sys
import threading
import traceback

from .config import validate
from .fleet import RETRY, read_frame
from .progress import pulse


def watch_control(fd: int):
    try:
        os.read(fd, 1)
    finally:
        # The node supervisor died or cancelled. Do not finish another update.
        os._exit(128)


def main():
    payload = read_frame()
    threading.Thread(target=watch_control, args=(sys.stdin.fileno(),), daemon=True).start()
    plan = payload["plan"]
    cfg = validate(payload["job"], plan)
    pulse()
    local_rank, slot = payload["local_rank"], payload["slot"]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch.distributed as dist

    from .distributed import connect, probe

    try:
        try:
            device = connect(cfg, plan, slot, local_rank)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            print(f"rendezvous port {plan['port']} is occupied", file=sys.stderr, flush=True)
            return RETRY
        pulse()
        if payload["mode"] in ("probe", "qualify"):
            probe(device)
            pulse()
        if payload["mode"] != "probe":
            from .training import train

            train(cfg, plan, device, qualify=payload["mode"] == "qualify")
        dist.barrier()
        dist.destroy_process_group()
        return 0
    except (dist.DistError, ConnectionError, TimeoutError):
        traceback.print_exc()
        return RETRY
    except Exception as exc:
        traceback.print_exc()
        if isinstance(exc, RuntimeError) and any(
            s in str(exc).lower()
            for s in (
                "connection closed by peer",
                "connection reset by peer",
                "broken pipe",
                "connection timed out",
                "timed out waiting",
                "ncclremoteerror",
            )
        ):
            return RETRY
        return 2


if __name__ == "__main__":
    sys.exit(main())

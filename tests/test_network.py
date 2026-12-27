import os
import socket

import pytest

from hematrain.network import bind_fabric, check_address, listen_fd


def test_private_only():
    for ip in ["10.0.0.1", "172.31.255.1", "192.168.50.2", "100.87.1.2"]:
        assert check_address(ip, single=False) == ip
    for ip in ["127.0.0.1", "0.0.0.0", "8.8.8.8", "169.254.169.254", "192.0.2.3", "224.0.0.1"]:
        with pytest.raises(ValueError):
            check_address(ip, single=False)


def test_public_dns_becomes_unusable(monkeypatch):
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **kw: [(None, None, None, None, ("8.8.8.8", 0))]
    )
    with pytest.raises(ValueError, match="private"):
        bind_fabric({"nodes": [{"address": "untrusted.example"}]}, 0)


def test_listener_bound_to_loopback_only(monkeypatch):
    for key in ["GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY"]:
        monkeypatch.setenv(key, "test")
    addr = bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    assert os.environ["NCCL_SOCKET_IFNAME"] == "=" + os.environ["GLOO_SOCKET_IFNAME"]
    with socket.socket(fileno=listen_fd(addr, 0)) as sock:
        assert sock.getsockname()[0] == "127.0.0.1"


def test_probe_reports_only_completed_collectives(monkeypatch):
    import torch

    from hematrain import distributed as comm

    progress = []
    monkeypatch.setattr(comm, "pulse", lambda: progress.append(True))
    monkeypatch.setattr(comm.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(comm.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(comm.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(comm.dist, "barrier", lambda: None)
    monkeypatch.setattr(comm.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(comm.dist, "all_gather", lambda slots, buf: slots[0].copy_(buf))
    comm.probe(torch.device("cpu"))
    assert len(progress) == 2 * 2 * 8

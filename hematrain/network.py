"""Pin rendezvous and TCP collectives to private addresses assigned to this job."""

from __future__ import annotations

import os
import socket
from ipaddress import IPv4Address, IPv4Network

import psutil

_PRIVATE = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")))


def check_address(host: str, *, single: bool) -> str:
    address = IPv4Address(host)
    if single and address.is_loopback:
        return host
    if not any(address in network for network in _PRIVATE):
        raise ValueError("each rendezvous address must be on a trusted private IPv4 fabric")
    return str(address)


def bind_fabric(plan: dict, slot: int) -> str:
    nodes = plan["nodes"]
    by_slot = []
    for node in nodes:
        records = socket.getaddrinfo(
            node["address"], None, family=socket.AF_INET, type=socket.SOCK_STREAM
        )
        addresses = {check_address(r[4][0], single=len(nodes) == 1) for r in records}
        if len(addresses) != 1:
            raise ValueError("each node requires a single unambiguous private IPv4 address")
        by_slot.append(addresses.pop())
    if len(set(by_slot)) != len(nodes):
        raise ValueError("node addresses resolve to the same IPv4 address")
    own = by_slot[slot]
    interfaces = [
        name
        for name, entries in psutil.net_if_addrs().items()
        if any(item.family == socket.AF_INET and item.address == own for item in entries)
    ]
    if len(interfaces) != 1:
        raise ValueError(f"expected exactly one local interface for {own}")
    os.environ["GLOO_SOCKET_IFNAME"] = interfaces[0]
    os.environ["NCCL_SOCKET_IFNAME"] = "=" + interfaces[0]
    os.environ["NCCL_SOCKET_FAMILY"] = "AF_INET"
    return by_slot[0]


def listen_fd(host: str, port: int) -> int:
    """Transfer ownership of this pre-bound descriptor to TCPStore."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return sock.detach()

"""Strict, data-only job input. No imports, eval, shell fragments or credentials in a job."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .network import check_address


def decode(text: str) -> dict:
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate job field: {key}")
            out[key] = value
        return out

    def invalid(value):
        raise ValueError(f"invalid JSON number: {value}")

    result = json.loads(text, object_pairs_hook=unique, parse_constant=invalid)
    if type(result) is not dict:
        raise ValueError("expected a JSON object")
    return result


def integer(value: object, key: str, lower: int = 1, upper: int = 2**31 - 1) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"expected integer {key} in [{lower},{upper}]")


def text(value: object, key: str) -> None:
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise ValueError(f"expected nonempty string for {key}")


@dataclass(frozen=True)
class Train:
    data: str
    output: str
    steps: int
    shards: list[str] = field(default_factory=lambda: ["train.jsonl"])
    model: str = "tiny"
    mode: str = "sft"
    device: str = "cpu"
    dtype: str = "float32"
    strategy: str = "ddp"
    seed: int = 42
    max_length: int = 128
    lr: float = 0.001
    clip: float = 1.0
    lora_rank: int = 8
    lora_alpha: int = 16
    targets: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    prefetch: int = 2
    checkpoint_every: int = 10
    async_checkpoint: bool = False
    keep_last: int = 3
    timeout_seconds: int = 300
    generations: int = 4
    max_new_tokens: int = 16
    temperature: float = 1.0
    beta: float = 0.0
    clip_epsilon: float = 0.2
    policy_updates: int = 1
    activation_checkpointing: bool = False
    adapter: str | None = None
    allow_unverified_adapter: bool = False
    kl_reference: str = "initial"
    local_steps: int = 1
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    gradient_compression: str = "none"
    prefix_sharing: bool = False
    retain_rollout_weights: bool = False
    rollout_weight_budget_mib: int = 0
    benchmark_warmup: int = 0

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> Train:
        if type(raw) is not dict:
            raise ValueError("train must be an object")
        try:
            cfg = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"invalid train config: {exc}") from exc
        for name in ("data", "model", "output"):
            text(getattr(cfg, name), name)
        if cfg.adapter is not None:
            text(cfg.adapter, "adapter")
        for name in ("shards", "targets"):
            items = getattr(cfg, name)
            if type(items) is not list or not items:
                raise ValueError(f"{name} must be a nonempty list")
            for item in items:
                text(item, name)
            if len(items) != len(set(items)):
                raise ValueError(f"duplicate entries in {name}")
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in cfg.shards):
            raise ValueError("shards must be relative to data")
        for key, allowed in {
            "mode": ("sft", "grpo"),
            "device": ("cpu", "cuda"),
            "dtype": ("float32", "bfloat16"),
            "strategy": ("ddp", "fsdp", "hsdp", "diloco"),
            "gradient_compression": ("none", "fp16", "int8", "int12"),
        }.items():
            if getattr(cfg, key) not in allowed:
                raise ValueError(f"{key} must be one of {allowed}")
        for name, minimum, maximum in (
            ("steps", 1, 2**31 - 1),
            ("seed", 0, 2**32 - 1),
            ("max_length", 3, 1048576),
            ("lora_rank", 1, 4096),
            ("lora_alpha", 1, 65536),
            ("prefetch", 0, 64),
            ("checkpoint_every", 1, 2**31 - 1),
            ("keep_last", 1, 1024),
            ("timeout_seconds", 5, 86400),
            ("generations", 2, 1024),
            ("max_new_tokens", 1, 1048576),
            ("policy_updates", 1, 64),
            ("local_steps", 1, 65536),
            ("benchmark_warmup", 0, 2**31 - 1),
            ("rollout_weight_budget_mib", 0, 2**31 - 1),
        ):
            integer(getattr(cfg, name), name, minimum, maximum)
        for key in ("lr", "clip", "temperature", "clip_epsilon", "beta", "outer_lr", "outer_momentum"):
            v = getattr(cfg, key)
            if (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or v < 0
                or (key != "beta" and v == 0)
            ):
                raise ValueError(f"invalid {key}")
        if cfg.benchmark_warmup and (
            cfg.strategy == "diloco"
            or cfg.steps < cfg.benchmark_warmup + 2
            or cfg.checkpoint_every < cfg.steps
        ):
            raise ValueError("benchmark requires synchronous training, a timed step and final-only save")
        if cfg.gradient_compression != "none" and cfg.strategy != "ddp":
            raise ValueError("gradient_compression requires strategy=ddp")
        if cfg.strategy == "diloco":
            if cfg.local_steps < 2:
                raise ValueError("diloco requires local_steps >= 2")
            if cfg.steps % cfg.local_steps or cfg.checkpoint_every % cfg.local_steps:
                raise ValueError("steps and checkpoint_every must be multiples of local_steps")
            if cfg.outer_momentum >= 1:
                raise ValueError("outer_momentum must be between zero and one")
        elif {"local_steps", "outer_lr", "outer_momentum"} & raw.keys():
            raise ValueError("outer optimizer fields require strategy=diloco")
        if cfg.clip_epsilon >= 1:
            raise ValueError("clip_epsilon must be below 1")
        if type(cfg.allow_unverified_adapter) is not bool or (
            cfg.allow_unverified_adapter and not cfg.adapter
        ):
            raise ValueError("allow_unverified_adapter requires a boolean and an adapter path")
        if cfg.kl_reference not in ("initial", "base") or (cfg.kl_reference == "base" and not cfg.beta):
            raise ValueError("kl_reference must be initial, or base when beta is positive")
        if type(cfg.async_checkpoint) is not bool:
            raise ValueError("async_checkpoint must be a boolean")
        if type(cfg.prefix_sharing) is not bool:
            raise ValueError("prefix_sharing must be a boolean")
        if type(cfg.retain_rollout_weights) is not bool or (
            cfg.retain_rollout_weights and (cfg.mode != "grpo" or cfg.strategy not in {"fsdp", "hsdp"})
        ):
            raise ValueError("retain_rollout_weights is a boolean for sharded GRPO only")
        if cfg.rollout_weight_budget_mib and not cfg.retain_rollout_weights:
            raise ValueError("rollout_weight_budget_mib requires retain_rollout_weights")
        if type(cfg.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be a boolean")
        if cfg.mode == "grpo" and cfg.activation_checkpointing:
            raise ValueError("activation checkpointing is SFT-only")
        if cfg.mode == "sft" and (cfg.policy_updates != 1 or cfg.beta):
            raise ValueError("policy_updates and beta require grpo")
        if cfg.device == "cpu" and cfg.dtype != "float32":
            raise ValueError("use float32 on CPU")
        return cfg

    def identity(self) -> dict:
        return {
            k: v
            for k, v in asdict(self).items()
            if (self.strategy == "diloco" or k not in {"local_steps", "outer_lr", "outer_momentum"})
            # Keep the identity of existing uncompressed checkpoints.
            and not (k == "gradient_compression" and v == "none")
            and not (
                k
                in {
                    "prefix_sharing",
                    "retain_rollout_weights",
                    "rollout_weight_budget_mib",
                    "benchmark_warmup",
                }
                and not v
            )
            and k
            not in {
                "data",
                "output",
                "model",
                "adapter",
                "steps",
                "prefetch",
                "checkpoint_every",
                "async_checkpoint",
                "keep_last",
                "timeout_seconds",
            }
        }


_HOST = re.compile(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
_ADDR = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")


def validate(job: dict, plan: dict) -> Train:
    """Enforce the Blood/worker protocol boundary before any process is launched."""
    if set(job) != {"cluster", "train"} or type(job["cluster"]) is not dict:
        raise ValueError("expected exactly cluster and train")
    c = job["cluster"]
    if (
        set(c) - {"replica_workers"}
        != {
            "nodes",
            "workers",
            "target_nodes",
            "min_nodes",
            "global_batch",
            "micro_batch",
            "retries",
            "port",
        }
        or type(c["nodes"]) is not list
    ):
        raise ValueError("invalid cluster fields")
    if plan.get("protocol") != 2:
        raise ValueError("incompatible launcher protocol")
    for key in (
        "workers",
        "target_nodes",
        "min_nodes",
        "global_batch",
        "micro_batch",
        "port",
        "retries",
    ):
        integer(c[key], key, 0 if key == "retries" else 1, 2**32)
    integer(c.get("replica_workers", 0), "replica_workers", 0, 256)
    width = c.get("replica_workers") or c["workers"]
    if (
        c["workers"] % width
        or plan["replica_workers"] != width
        or plan["replicas"] * width != plan["world"]
    ):
        raise ValueError("invalid replica placement")
    integer(plan["attempt"], "attempt", 0, min(c["retries"], 32))
    integer(plan["port"], "port", 1024, 65535)
    integer(plan["accumulate"], "accumulate", 1, 2**32)
    for n in c["nodes"]:
        if type(n) is not dict or set(n) != {"host", "address"}:
            raise ValueError("nodes require host and address")
        if not _HOST.fullmatch(n["host"]) or not _ADDR.fullmatch(n["address"]):
            raise ValueError("use an SSH alias and a private DNS name or IPv4 address")
        if all(x.isdigit() or x == "." for x in n["address"]):
            check_address(n["address"], single=len(c["nodes"]) == 1)
    nodes = plan["nodes"]
    if not 1 <= c["min_nodes"] <= len(nodes) <= c["target_nodes"] <= len(c["nodes"]) <= 64:
        raise ValueError("invalid placement size")
    if len({n["host"] for n in nodes}) != len(nodes) or any(n not in c["nodes"] for n in nodes):
        raise ValueError("placement includes unauthorized or duplicate node")
    if not (
        plan["world"] == c["workers"] * len(nodes)
        and plan["master"] == nodes[0]["address"]
        and plan["port"] == c["port"] + plan["attempt"]
        and all(plan[k] == c[k] for k in ("workers", "micro_batch", "global_batch"))
        and plan["world"] * plan["accumulate"] * plan["micro_batch"] == c["global_batch"]
    ):
        raise ValueError("inconsistent placement")
    cfg = Train.parse(job["train"])
    if cfg.gradient_compression in ("int8", "int12") and c["target_nodes"] * c["workers"] != 2:
        raise ValueError("quantized gradient exchange requires exactly two target ranks")
    if "replica_workers" in c and cfg.strategy not in ("diloco", "hsdp"):
        raise ValueError("replica_workers is only used for diloco and hsdp")
    if any(n["host"] != "local" for n in c["nodes"]):
        paths = [cfg.output, cfg.data] + ([cfg.model] if cfg.model != "tiny" else [])
        if cfg.adapter:
            paths.append(cfg.adapter)
        if not all(Path(p).is_absolute() for p in paths):
            raise ValueError("SSH runs require absolute data/output/model/adapter paths")
    return cfg

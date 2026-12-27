"""Materialize one transformer block at a time before its FSDP2 wrap."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .config import Train
from .progress import pulse


def skeleton(cfg: Train):
    from .model import SELECTIVE_MODELS

    config = AutoConfig.from_pretrained(cfg.model, local_files_only=True, trust_remote_code=False)
    if config.model_type not in SELECTIVE_MODELS or getattr(config, "quantization_config", None):
        raise ValueError("blockwise FSDP loading requires unquantized Llama, Mistral, Qwen2 or Qwen3")
    # Buffers (e.g. rotary frequencies) are derived from the config, not the weights.
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=getattr(torch, cfg.dtype),
            trust_remote_code=False,
        )
    model.tie_weights()
    if any(t.is_meta for t in model.buffers()):
        raise ValueError("this model has buffers that cannot be initialized on CPU")
    return model


def initialize_lora(model, seed: int):
    """Ordinary linear LoRA initialization, identical for DDP and lazy FSDP."""
    torch.manual_seed(seed)
    for name, p in list(model.named_parameters()):
        if not p.requires_grad:
            continue
        mod, _, attr = name.rpartition(".")
        param = nn.Parameter(torch.empty(p.shape, dtype=torch.float32, device="cpu"))
        if ".lora_A." in name:
            nn.init.kaiming_uniform_(param, a=math.sqrt(5))
        elif ".lora_B." in name:
            nn.init.zeros_(param)
        else:
            raise ValueError(f"expected only linear LoRA parameters, got {name}")
        setattr(model.get_submodule(mod), attr, param)


class BlockReader:
    """All references held here are names or modules, never full-weight copies."""

    def __init__(self, model, directory):
        from .model import _model_files, _unique_json, _validate_weight_indexes

        root = Path(directory).resolve(strict=True)
        files = _model_files(root)
        _validate_weight_indexes(files)
        if "model.safetensors" in files:
            filename = files["model.safetensors"]
            with safe_open(filename, framework="pt", device="cpu") as handle:
                self.paths = dict.fromkeys(handle.keys(), filename)
        elif "model.safetensors.index.json" in files:
            shard_map = _unique_json(files["model.safetensors.index.json"])["weight_map"]
            self.paths = {key: files[path] for key, path in shard_map.items()}
        else:
            raise ValueError("expected model.safetensors or model.safetensors.index.json")
        self.mapping = {}
        root_model = model.get_base_model()
        for name, param in root_model.named_parameters(remove_duplicate=False):
            if not param.is_meta:
                continue
            key = name.replace(".base_layer.", ".")
            if key in self.paths:
                self.mapping.setdefault(id(param), key)
        self.unused = set(self.paths)
        self.consumed = 0

    def materialize(self, module):
        # Re-use existing objects for tied input/output embeddings at the root.
        shared = {}
        for name, param in list(module.named_parameters(remove_duplicate=False)):
            if not param.is_meta:
                continue
            key = self.mapping.get(id(param))
            if not key:
                raise ValueError(f"missing weight for {name}")
            if id(param) not in shared:
                with safe_open(self.paths[key], framework="pt", device="cpu") as handle:
                    tensor = handle.get_tensor(key)
                if tensor.shape != param.shape or not tensor.is_floating_point():
                    raise ValueError(f"unsupported weight shape or dtype for {key}")
                shared[id(param)] = nn.Parameter(tensor.to(param.dtype), requires_grad=False)
                self.unused.discard(key)
                self.consumed += 1
            path, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(path), leaf, shared[id(param)])
        pulse()

    def check_complete(self, model):
        if any(p.is_meta for p in model.parameters()) or self.unused or not self.consumed:
            raise ValueError(f"incomplete model load, unexpected keys: {sorted(self.unused)[:4]}")

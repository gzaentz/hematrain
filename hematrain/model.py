"""Local-only causal models, LoRA and export. No custom model code is executed."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Train
from .progress import progressed

SELECTIVE_MODELS = {"llama", "mistral", "qwen2", "qwen3"}


def base_identity(cfg):
    if cfg.model != "tiny":
        return directory_digest(cfg.model)
    return hashlib.sha256(f"tiny-v1-{cfg.seed}".encode()).hexdigest()


def tiny():
    """A real randomly initialized Llama, with a local character vocabulary."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    symbols = ["<pad>", "<s>", "</s>", "<unk>", "\n"] + [chr(i) for i in range(32, 127)]
    raw = Tokenizer(models.WordLevel({v: i for i, v in enumerate(symbols)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    raw.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=4096,
    )
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        attention_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        use_cache=False,
    )
    return LlamaForCausalLM(cfg), tok


def _unique_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def _model_files(root: Path) -> dict[str, Path]:
    """Resolve snapshot files, accepting only in-tree links or HF cache blobs."""

    suffixes = {
        ".json",
        ".model",
        ".txt",
        ".safetensors",
        ".tiktoken",
        ".jinja",
        ".vocab",
        ".merges",
        ".spm",
        ".bpe",
    }
    blob_root = None
    if root.parent.name == "snapshots" and root.parent.parent.name.startswith("models--"):
        candidate = root.parent.parent / "blobs"
        if candidate.is_dir() and not candidate.is_symlink():
            blob_root = candidate.resolve(strict=True)
    files = {}

    def fail(error):
        raise error

    for current, dirs, names in os.walk(root, followlinks=False, onerror=fail):
        parent = Path(current)
        for name in dirs:
            if (parent / name).is_symlink():
                raise ValueError(f"symlinked model directory is unsupported: {parent / name}")
        for name in names:
            path = parent / name
            if path.suffix not in suffixes:
                continue
            resolved = path.resolve(strict=True)
            in_tree = resolved.is_relative_to(root)
            cache_blob = (
                blob_root is not None
                and resolved.parent == blob_root
                and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", resolved.name)
            )
            if not (in_tree or cache_blob) or not resolved.is_file():
                raise ValueError(f"model file escapes snapshot: {path}")
            files[path.relative_to(root).as_posix()] = resolved
    return files


def _validate_weight_indexes(files: dict[str, Path]) -> None:
    from pathlib import PurePosixPath, PureWindowsPath

    for name, path in files.items():
        if not name.endswith(".safetensors.index.json"):
            continue
        index = _unique_json(path)
        weights = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"invalid weight index: {name}")
        for key, shard in weights.items():
            if (
                not isinstance(key, str)
                or not isinstance(shard, str)
                or not shard
                or "\\" in shard
                or "\x00" in shard
                or PurePosixPath(shard).is_absolute()
                or PureWindowsPath(shard).drive
                or any(part in ("", ".", "..") for part in shard.split("/"))
                or not shard.endswith(".safetensors")
            ):
                raise ValueError(f"unsafe weight shard in {name}: {shard!r}")
            relative = (Path(name).parent / shard).as_posix()
            if relative not in files:
                raise ValueError(f"missing weight shard in {name}: {shard}")


def _content_digest(path, progress):
    content = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            content.update(block)
            progress()
    return content.digest()


def directory_digest(directory: str) -> str:
    """Hash model and tokenizer files recursively, including indexed weight shards."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"not a local model directory: {root}")
    files = _model_files(root)
    _validate_weight_indexes(files)
    h = hashlib.sha256()
    for name, path in sorted(files.items()):
        digest = _content_digest(path, progressed)
        h.update(name.encode("utf-8") + b"\0" + digest)
    if not files:
        raise ValueError(f"no model files found: {root}")
    return h.hexdigest()


def _export_root(root: Path) -> Path:
    """Accept only an atomic publication link to a sibling owned generation."""
    if not root.is_symlink():
        return root
    name = os.readlink(root)
    match = re.fullmatch(r"adapter-([0-9]{12})", root.name)
    if not match or not re.fullmatch(rf"\.export-{match[1]}-[a-z0-9_]{{8,64}}", name):
        raise ValueError("invalid adapter publication link")
    target = root.parent / name
    if target.is_symlink() or not target.is_dir() or not (target / "hematrain.json").is_file():
        raise ValueError("invalid adapter publication directory")
    return target


def _load_adapter(model, root: Path, cfg: Train) -> None:
    """Load only a complete, compatible standard LoRA adapter."""
    from peft import get_peft_model_state_dict

    # Validate links and shard indexes before opening any adapter files.
    real = _export_root(root)
    directory_digest(str(real))
    verified = os.path.lexists(root / "hematrain.json")
    if verified:
        _verify_export(root, base_id=model._hematrain_base_id)
    root = real
    meta = _unique_json(root / "adapter_config.json")
    if not isinstance(meta, dict):
        raise TypeError("invalid adapter config")
    expected = model.peft_config["default"].to_dict()
    expected = json.loads(
        json.dumps(
            expected,
            default=lambda value: sorted(value) if isinstance(value, set) else _unsupported(value),
        )
    )
    required = {"peft_type", "task_type", "r", "lora_alpha", "target_modules"}
    descriptive = {
        "base_model_name_or_path",
        "revision",
        "auto_mapping",
        "peft_version",
        "inference_mode",
    }
    if not required <= meta.keys() or any(
        key not in expected and key not in descriptive for key in meta
    ):
        raise ValueError("unsupported initial adapter configuration")
    targets = meta["target_modules"]
    if (
        type(targets) is not list
        or not all(type(t) is str for t in targets)
        or len(set(targets)) != len(targets)
        or set(targets) != set(cfg.targets)
    ):
        raise ValueError("initial adapter and LoRA targets disagree")
    expected["target_modules"] = sorted(expected["target_modules"])
    for key, value in meta.items():
        if key in descriptive:
            continue
        if key == "target_modules":
            value = sorted(value)
        if value != expected[key] or type(value) is not type(expected[key]):
            raise ValueError(f"unsupported initial adapter setting: {key}")
    weights = load_file(root / "adapter_model.safetensors")
    target = get_peft_model_state_dict(model, save_embedding_layers=False)
    if set(weights) != set(target):
        raise ValueError("initial adapter has unexpected or missing parameters")
    for key, value in weights.items():
        if (
            value.shape != target[key].shape
            or not value.is_floating_point()
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"invalid initial adapter tensor: {key}")
    if not verified and not cfg.allow_unverified_adapter:
        raise ValueError(
            "external adapter has no verified base ID. Verify the base and explicitly set allow_unverified_adapter"
        )
    incompat = set_peft_model_state_dict(model, weights)
    if incompat.unexpected_keys or any("lora_" in key for key in incompat.missing_keys):
        raise ValueError("initial adapter has unexpected or missing parameters")


def _freeze_reference(model):
    """Keep only the starting LoRA matrices for KL, sharing the frozen base."""
    from copy import deepcopy

    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    model.add_adapter("reference", deepcopy(model.peft_config["default"]))
    for key, source in params.items():
        target = key.replace(".default.", ".reference.")
        if target == key or model.get_parameter(target).shape != source.shape:
            raise ValueError(f"invalid LoRA reference mapping: {key}")
        path, _, leaf = target.rpartition(".")
        # Lazy FSDP constructs the base on meta. Assign actual CPU tensors.
        setattr(
            model.get_submodule(path),
            leaf,
            torch.nn.Parameter(source.detach().clone(), requires_grad=False),
        )
    model.set_adapter("default")


def _unsupported(value):
    raise TypeError(f"unsupported adapter configuration value: {type(value).__name__}")


def _check_rollout_positions(config, length):
    """A completion must use the same position frequencies at decode and rescore."""
    params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    if not isinstance(params, dict):
        return
    # Transformers supports a separate RoPE configuration per layer kind.
    for spec in [params, *params.values()]:
        if not isinstance(spec, dict) or spec.get("rope_type", spec.get("type")) != "longrope":
            continue
        limit = spec.get(
            "original_max_position_embeddings", getattr(config, "original_max_position_embeddings", None)
        )
        if type(limit) is not int or length > limit:
            raise ValueError(
                "GRPO with LongRoPE requires max_length + max_new_tokens within the original "
                "context so sampled and recomputed token probabilities use the same frequencies"
            )


def load(cfg: Train, *, base_id=None):
    torch.manual_seed(cfg.seed)
    if cfg.model == "tiny":
        base, tokenizer = tiny()
        base = base.to(dtype=getattr(torch, cfg.dtype))
    else:
        if not Path(cfg.model).is_dir():
            raise ValueError("model must be tiny or a local Hugging Face snapshot")
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model, local_files_only=True, trust_remote_code=False
        )
        if cfg.strategy in ("fsdp", "hsdp"):
            from .sharded import skeleton

            base = skeleton(cfg)
        else:
            base = AutoModelForCausalLM.from_pretrained(
                cfg.model,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=getattr(torch, cfg.dtype),
            )
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer must define EOS")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    context = cfg.max_length + (cfg.max_new_tokens if cfg.mode == "grpo" else 0)
    limit = getattr(base.config, "max_position_embeddings", None)
    if limit is not None and context > limit:
        raise ValueError(f"requested context {context} exceeds model limit {limit}")
    if cfg.mode == "grpo":
        _check_rollout_positions(base.config, context)
    if cfg.prefix_sharing:
        from .prefix import check_model

        check_model(base.config)
    base.config.use_cache = False
    if cfg.activation_checkpointing:
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    adapter = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        target_modules=cfg.targets,
        bias="none",
    )
    names = [name for name, _ in base.named_modules()]
    missing = [t for t in cfg.targets if not any(n == t or n.endswith("." + t) for n in names)]
    if missing:
        raise ValueError(f"LoRA target modules missing: {missing}")
    model = get_peft_model(base, adapter)
    model._hematrain_base_id = base_id or base_identity(cfg)
    if cfg.model != "tiny":
        from .sharded import initialize_lora

        initialize_lora(model, cfg.seed)
    if cfg.adapter:
        _load_adapter(model, Path(cfg.adapter), cfg)
        if cfg.beta and cfg.kl_reference == "initial":
            _freeze_reference(model)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("no trainable adapter parameters")
    return model, tokenizer


def _file_hash(path: Path, progress) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"export contains a non-regular file: {path}")
    digest = _content_digest(path, progress).hex()
    return {"size": path.stat().st_size, "sha256": digest}


def _adapter_digest(adapter: dict, progress=progressed) -> str:
    h = hashlib.sha256()
    if not isinstance(adapter, dict) or not adapter:
        raise ValueError("empty adapter state")
    for name, tensor in sorted(adapter.items()):
        if not isinstance(name, str) or not torch.is_tensor(tensor) or not tensor.is_floating_point():
            raise ValueError("invalid adapter state")
        value = tensor.detach().to("cpu").contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(f"non-finite adapter tensor: {name}")
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":"))
        h.update(header.encode("utf-8") + b"\0")
        h.update(value.reshape(-1).view(torch.uint8).numpy())
        progress()
    return h.hexdigest()


def _export_files(root: Path, progress=progressed) -> dict:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"invalid export directory: {root}")
    names = {p.name for p in root.iterdir()}
    required = {"adapter_config.json", "adapter_model.safetensors"}
    allowed = required | {"README.md", "hematrain.json"}
    if not required <= names or not names <= allowed:
        raise ValueError(f"unexpected or missing export files: {sorted(names)}")
    return {name: _file_hash(root / name, progress) for name in sorted(names - {"hematrain.json"})}


def _verify_export(
    root: Path, *, step=None, fingerprint=None, adapter_digest=None, base_id=None, progress=progressed
) -> dict:
    if root.is_symlink():
        link = root
        root = _export_root(link)
        if step is None:
            step = int(link.name.removeprefix("adapter-"))
    files = _export_files(root, progress)
    marker_path = root / "hematrain.json"
    if marker_path.is_symlink() or not marker_path.is_file():
        raise ValueError("export manifest missing or invalid")
    marker = _unique_json(marker_path)

    keys = {"version", "step", "run_fingerprint", "adapter_digest", "base_id", "files"}
    if (
        type(marker) is not dict
        or set(marker) != keys
        or type(marker["version"]) is not int
        or marker["version"] != 1
        or type(marker["step"]) is not int
        or marker["step"] < 0
        or type(marker["run_fingerprint"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", marker["run_fingerprint"])
        or type(marker["base_id"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", marker["base_id"])
        or type(marker["adapter_digest"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", marker["adapter_digest"])
        or marker["files"] != files
    ):
        raise ValueError("invalid or corrupt export manifest")
    for key, expected in (
        ("step", step),
        ("run_fingerprint", fingerprint),
        ("adapter_digest", adapter_digest),
        ("base_id", base_id),
    ):
        if expected is not None and marker[key] != expected:
            raise ValueError(f"export {key} does not match")
    if (
        _adapter_digest(load_file(root / "adapter_model.safetensors"), progress)
        != marker["adapter_digest"]
    ):
        raise ValueError("export adapter digest does not match its weights")
    return marker


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_output_directory(output: Path) -> None:
    missing = []
    path = output
    while not path.exists():
        missing.append(path)
        if path == path.parent:
            break
        path = path.parent
    for path in reversed(missing):
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        _sync_directory(path.parent)
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"invalid export output directory: {output}")


def _sync_export(root: Path) -> None:
    root = _export_root(root)
    for path in root.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_directory(root)


def _rename_noreplace(source: Path, dest: Path) -> None:
    """Atomically publish without replacing even an empty existing directory."""
    import ctypes
    import errno
    import sys

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(-100, os.fsencode(source), -100, os.fsencode(dest), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(os.fsencode(source), os.fsencode(dest), 4)
    else:
        raise OSError(errno.ENOTSUP, "atomic no-replace rename unavailable")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(dest))


def _publish_directory(source: Path, dest: Path) -> None:
    """Create a name once. On NFS use an atomic relative link to the synced tree."""
    import errno

    # Python 3.12 mkdtemp returns an absolute path even for a relative
    # output. Check directory identity, keeping the user's path untouched.
    if source.name == dest.name or not source.parent.samefile(dest.parent):
        raise ValueError("publication requires distinct names in one directory")
    try:
        _rename_noreplace(source, dest)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EINVAL, errno.ENOSYS):
            raise
        # Persist the generation's directory entry before exposing the link.
        # symlink fails on an existing destination, even an empty directory.
        _sync_directory(source.parent)
        os.symlink(source.name, dest, target_is_directory=True)


def _discard_unpublished(stage: Path, dest: Path, attempted: bool) -> None:
    """A lost network reply can leave a successfully published link."""
    import errno
    import shutil

    if attempted:
        try:
            if os.readlink(dest) == stage.name:
                return
        except OSError as exc:
            # Even ENOENT can be a stale negative lookup after a lost NFS
            # reply. Only EINVAL establishes a visible non-link destination.
            if exc.errno != errno.EINVAL:
                return
    if stage.exists():
        shutil.rmtree(stage)


def export(
    model, adapter: dict, output: Path, step: int, fingerprint: str, *, progress=progressed
) -> Path:
    """Publish a verified, immutable PEFT adapter without overwriting an export."""
    import errno

    from peft import get_peft_model_state_dict

    if (
        type(step) is not int
        or step < 0
        or type(fingerprint) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
    ):
        raise ValueError("invalid export step or run fingerprint")
    expected = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(adapter) != set(expected) or any(
        adapter[name].shape != p.shape or adapter[name].dtype != p.dtype for name, p in expected.items()
    ):
        raise ValueError("export adapter does not match trainable model parameters")
    # PEFT translates in-memory adapter names to portable on-disk keys.
    portable = get_peft_model_state_dict(model, state_dict=adapter, save_embedding_layers=False)
    if len(portable) != len(adapter):
        raise ValueError("PEFT export does not include the complete adapter")
    digest = _adapter_digest(portable, progress)
    progress()
    output = Path(output)
    _ensure_output_directory(output)
    dest = output / f"adapter-{step:012d}"
    if os.path.lexists(dest):
        _verify_export(
            dest,
            progress=progress,
            step=step,
            fingerprint=fingerprint,
            adapter_digest=digest,
            base_id=model._hematrain_base_id,
        )
        progress()
        _sync_export(dest)
        _sync_directory(output)
        return dest
    stage = Path(tempfile.mkdtemp(dir=output, prefix=f".export-{step:012d}-"))
    attempted = False
    try:
        model.save_pretrained(
            stage,
            state_dict=adapter,
            selected_adapters=["default"],
            safe_serialization=True,
            save_embedding_layers=False,
        )
        progress()
        stored = load_file(stage / "adapter_model.safetensors")
        if set(stored) != set(portable) or any(
            not torch.equal(stored[key], portable[key].detach().cpu()) for key in stored
        ):
            raise ValueError("PEFT export does not match the complete adapter")
        progress()
        marker = {
            "version": 1,
            "step": step,
            "run_fingerprint": fingerprint,
            "adapter_digest": digest,
            "base_id": model._hematrain_base_id,
            "files": _export_files(stage, progress),
        }
        with (stage / "hematrain.json").open("x", encoding="utf-8") as stream:
            json.dump(marker, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        _sync_export(stage)
        progress()
        _verify_export(
            stage,
            progress=progress,
            step=step,
            fingerprint=fingerprint,
            adapter_digest=digest,
            base_id=model._hematrain_base_id,
        )
        progress()
        try:
            attempted = True
            _publish_directory(stage, dest)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            _verify_export(
                dest,
                progress=progress,
                step=step,
                fingerprint=fingerprint,
                adapter_digest=digest,
                base_id=model._hematrain_base_id,
            )
            _sync_export(dest)
        else:
            stage = None
        _sync_directory(output)
        return dest
    finally:
        if stage is not None:
            _discard_unpublished(stage, dest, attempted)

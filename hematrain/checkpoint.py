"""Atomic adapter-only checkpoints, optionally published by a bounded background writer."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import time
import uuid
import warnings
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import torch

_VERSION = 1
_RUN = ".blood-checkpoint-run.json"
_LOCK = ".blood-checkpoint.lock"
_PENDING = re.compile(r"\.blood-pending-([0-9a-f]{32})\Z")
_FINAL = re.compile(r"blood-ckpt-([0-9]{20})-([0-9]{20})-([0-9a-f]{32})\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_FILES = {"owner.json", "manifest.json", "state.pt"}
_MAX_JSON = 16 * 1024
_CHUNK = 1024 * 1024


class CheckpointError(RuntimeError):
    """Invalid store or no recoverable checkpoint."""


class CheckpointMismatch(CheckpointError):
    """The store or checkpoint belongs to another run."""


def _json_value(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [_json_value(item) for item in value]
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def fingerprint_run(spec: Mapping[str, Any]) -> str:
    """Hash a stable JSON run specification. Include all compatibility inputs."""
    if not isinstance(spec, Mapping):
        raise TypeError("run specification must be a mapping")
    return hashlib.sha256(_json_bytes(dict(spec))).hexdigest()


def _snapshot(value: Any) -> Any:
    """Copy tensors to CPU and permit only weights-only-safe builtins."""
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        return value.detach().to(device="cpu", copy=True)
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if type(key) not in (str, int):
                raise TypeError("state dictionary keys must be strings or integers")
            result[key] = _snapshot(item)
        return result
    if type(value) is list:
        return [_snapshot(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item) for item in value)
    raise TypeError(f"Unsupported checkpoint state: {type(value).__name__}")


def _check_loaded_value(value: Any) -> None:
    """Reject unexpected objects even if the restricted loader permits them."""
    if type(value) is torch.Tensor or value is None or type(value) in (bool, int, str):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) not in (str, int):
                raise CheckpointError("Invalid state dictionary key")
            _check_loaded_value(item)
        return
    if type(value) in (list, tuple):
        for item in value:
            _check_loaded_value(item)
        return
    raise CheckpointError(f"Unsupported state value: {type(value).__name__}")


def _validate_state(state: Any, fingerprint: str, step: int) -> None:
    _check_loaded_value(state)
    required = {
        "version",
        "run_fingerprint",
        "step",
        "data_cursor",
        "adapter_state",
        "optimizer_state",
        "rng_states",
        "training_state",
    }
    if type(state) is not dict or set(state) != required:
        raise CheckpointError("Invalid checkpoint state schema")
    if type(state["version"]) is not int or state["version"] != _VERSION:
        raise CheckpointError("Unsupported checkpoint state version")
    if state["run_fingerprint"] != fingerprint:
        raise CheckpointMismatch("Checkpoint state has a different run fingerprint")
    if type(state["step"]) is not int or state["step"] != step:
        raise CheckpointError("Checkpoint state step does not match its manifest")
    try:
        _json_value(state["data_cursor"])
    except (TypeError, ValueError) as exc:
        raise CheckpointError("Invalid data cursor") from exc
    adapter = state["adapter_state"]
    if (
        type(adapter) is not dict
        or not adapter
        or not all(
            type(key) is str and isinstance(value, torch.Tensor) for key, value in adapter.items()
        )
    ):
        raise CheckpointError("adapter_state must be a nonempty string-to-tensor dict")
    for key in ("optimizer_state", "rng_states", "training_state"):
        if type(state[key]) is not dict:
            raise CheckpointError(f"{key} must be a dict")
    if not state["rng_states"]:
        raise CheckpointError("rng_states must contain the gathered rank states")


def _regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def _directory(path: Path) -> bool:
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def _open_read(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise CheckpointError(f"Not a regular file: {path}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _read_json(path: Path) -> Any:
    with _open_read(path) as stream:
        data = stream.read(_MAX_JSON + 1)
    if len(data) > _MAX_JSON:
        raise CheckpointError(f"Metadata too large: {path}")
    try:
        return json.loads(data, object_pairs_hook=_pairs)
    except (ValueError, UnicodeError) as exc:
        raise CheckpointError(f"Invalid JSON: {path}") from exc


def _digest(stream) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(_CHUNK):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


class CheckpointStore:
    """A single-run checkpoint directory. Only rank zero may call save()."""

    def __init__(self, root: str | Path, *, run_fingerprint: str, keep_last: int = 3):
        if type(run_fingerprint) is not str or not _HASH.fullmatch(run_fingerprint):
            raise ValueError("run_fingerprint must be a lowercase SHA-256 hex digest")
        if type(keep_last) is not int or keep_last < 1:
            raise ValueError("keep_last must be a positive integer")
        self.root = Path(root)
        self.run_fingerprint = run_fingerprint
        self.keep_last = keep_last
        self.loaded_digest: str | None = None

    @contextlib.contextmanager
    def _lock(self, *, write: bool) -> Iterator[None]:
        if write:
            missing = []
            path = self.root
            while not path.exists():
                missing.append(path)
                if path == path.parent:
                    break
                path = path.parent
            for path in reversed(missing):
                try:
                    path.mkdir(mode=0o700)
                    _fsync_dir(path.parent)
                except FileExistsError:
                    pass
        if not _directory(self.root):
            raise CheckpointError(f"Checkpoint root is not a directory: {self.root}")
        flags = (os.O_RDWR | os.O_CREAT) if write else os.O_RDONLY
        try:
            fd = os.open(self.root / _LOCK, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        except FileNotFoundError as exc:
            raise CheckpointError("Checkpoint store has not been initialized") from exc
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise CheckpointError("Invalid checkpoint lock")
            fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            yield
        finally:
            os.close(fd)

    def _identity(self, *, initialize: bool) -> None:
        path = self.root / _RUN
        expected = {"version": _VERSION, "run_fingerprint": self.run_fingerprint}
        if not os.path.lexists(path):
            if not initialize:
                raise CheckpointError("Checkpoint store has no run identity")
            if any(_FINAL.fullmatch(p.name) or _PENDING.fullmatch(p.name) for p in self.root.iterdir()):
                raise CheckpointError("Unidentified checkpoint files in store")
            temporary = self.root / (".blood-identity-" + uuid.uuid4().hex)
            try:
                _write_new(temporary, _json_bytes(expected))
                os.replace(temporary, path)
                _fsync_dir(self.root)
            finally:
                if _regular(temporary):
                    temporary.unlink()
        actual = _read_json(path)
        if actual != expected:
            raise CheckpointMismatch("Checkpoint root has a different or invalid run identity")

    def _owner(self, ident: str) -> dict:
        return {"version": _VERSION, "run_fingerprint": self.run_fingerprint, "id": ident}

    def _candidates(self) -> list[Path]:
        return sorted(
            (path for path in self.root.iterdir() if _FINAL.fullmatch(path.name)),
            key=lambda path: path.name,
            reverse=True,
        )

    def _manifest(self, path: Path) -> dict:
        match = _FINAL.fullmatch(path.name)
        if not match or not _directory(path):
            raise CheckpointError("Invalid checkpoint directory")
        step, created, ident = match.groups()
        owner = _read_json(path / "owner.json")
        if isinstance(owner, dict) and owner.get("run_fingerprint") != self.run_fingerprint:
            raise CheckpointMismatch("Checkpoint directory belongs to a different run")
        if owner != self._owner(ident):
            raise CheckpointError("Invalid checkpoint owner")
        manifest = _read_json(path / "manifest.json")
        keys = {"version", "run_fingerprint", "id", "step", "created_ns", "size", "sha256"}
        if type(manifest) is not dict or set(manifest) != keys:
            raise CheckpointError("Invalid manifest schema")
        if manifest["run_fingerprint"] != self.run_fingerprint:
            raise CheckpointError("Checkpoint manifest fingerprint is invalid")
        if (
            type(manifest["version"]) is not int
            or manifest["version"] != _VERSION
            or manifest["id"] != ident
            or type(manifest["step"]) is not int
            or manifest["step"] != int(step)
            or type(manifest["created_ns"]) is not int
            or manifest["created_ns"] != int(created)
            or type(manifest["size"]) is not int
            or manifest["size"] < 0
            or type(manifest["sha256"]) is not str
            or not _HASH.fullmatch(manifest["sha256"])
        ):
            raise CheckpointError("Invalid manifest fields")
        return manifest

    @staticmethod
    def _verify_payload(stream, manifest: dict) -> None:
        if os.fstat(stream.fileno()).st_size != manifest["size"]:
            raise CheckpointError("Checkpoint payload size mismatch")
        size, digest = _digest(stream)
        if size != manifest["size"] or digest != manifest["sha256"]:
            raise CheckpointError("Checkpoint payload digest mismatch")
        stream.seek(0)

    def _remove_owned(self, path: Path, ident: str, *, pending: bool) -> bool:
        """Remove only known regular files from a positively identified directory."""
        if not _directory(path):
            return False
        try:
            if _read_json(path / "owner.json") != self._owner(ident):
                return False
            names = {entry.name for entry in path.iterdir()}
            if not names <= _FILES or not all(_regular(path / name) for name in names):
                return False
            if not pending:
                self._manifest(path)
                staging = self.root / (".blood-pending-" + ident)
                if os.path.lexists(staging):
                    return False
                # Unpublish atomically before removing files. A crash during
                # deletion leaves an owned staging directory for the next save.
                os.rename(path, staging)
                _fsync_dir(self.root)
                path = staging
            for name in names - {"owner.json"}:
                (path / name).unlink()
            (path / "owner.json").unlink()
            path.rmdir()
            return True
        except (OSError, CheckpointError, ValueError):
            return False

    def _clean_pending(self) -> None:
        for path in self.root.iterdir():
            match = _PENDING.fullmatch(path.name)
            if match:
                self._remove_owned(path, match.group(1), pending=True)

    def _prune(self) -> None:
        good = 0
        owned = []
        for path in self._candidates():
            try:
                manifest = self._manifest(path)
                owned.append((path, manifest["id"]))
                with _open_read(path / "state.pt") as stream:
                    self._verify_payload(stream, manifest)
                good += 1
                if good <= self.keep_last:
                    owned.pop()
            except CheckpointMismatch:
                raise
            except (OSError, CheckpointError, ValueError):
                continue
        # Preserve corrupt copies if fewer than keep_last good copies exist.
        if good >= self.keep_last:
            for path, ident in owned:
                self._remove_owned(path, ident, pending=False)
        _fsync_dir(self.root)

    def _stage(
        self,
        *,
        rank: int,
        step: int,
        data_cursor: Any,
        adapter_state: dict,
        optimizer_state: dict,
        rng_states: dict,
        training_state: dict | None = None,
    ) -> dict:
        """Synchronously capture an owned CPU snapshot."""
        if type(rank) is not int or rank != 0:
            raise ValueError("Only rank zero may write checkpoints")
        if type(step) is not int or not 0 <= step < 10**20:
            raise ValueError("step must be a nonnegative integer below 10**20")
        state = _snapshot(
            {
                "version": _VERSION,
                "run_fingerprint": self.run_fingerprint,
                "step": step,
                "data_cursor": _json_value(data_cursor),
                "adapter_state": adapter_state,
                "optimizer_state": optimizer_state,
                "rng_states": rng_states,
                "training_state": {} if training_state is None else training_state,
            }
        )
        _validate_state(state, self.run_fingerprint, step)
        return state

    def save(self, **fields) -> Path:
        """Synchronously publish a CPU snapshot. Requires a strictly newer step."""
        return self._publish(self._stage(**fields))

    def _publish(self, state) -> Path:
        step = state["step"]
        with self._lock(write=True):
            self._identity(initialize=True)
            self._clean_pending()
            latest_step = None
            for existing in self._candidates():
                try:
                    manifest = self._manifest(existing)
                    if latest_step is not None:
                        continue
                    with _open_read(existing / "state.pt") as stream:
                        self._verify_payload(stream, manifest)
                except CheckpointMismatch:
                    raise
                except (OSError, CheckpointError, ValueError):
                    continue
                latest_step = manifest["step"]
            if latest_step is not None and step <= latest_step:
                raise CheckpointError("New checkpoint step must exceed the latest valid step")
            ident = uuid.uuid4().hex
            created = time.time_ns()
            pending = self.root / (".blood-pending-" + ident)
            target = self.root / f"blood-ckpt-{step:020d}-{created:020d}-{ident}"
            pending.mkdir(mode=0o700)
            try:
                _write_new(pending / "owner.json", _json_bytes(self._owner(ident)))
                fd = os.open(
                    pending / "state.pt", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                with os.fdopen(fd, "wb") as stream:
                    torch.save(state, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                with _open_read(pending / "state.pt") as stream:
                    size, digest = _digest(stream)
                manifest = {
                    "version": _VERSION,
                    "run_fingerprint": self.run_fingerprint,
                    "id": ident,
                    "step": step,
                    "created_ns": created,
                    "size": size,
                    "sha256": digest,
                }
                _write_new(pending / "manifest.json", _json_bytes(manifest))
                _fsync_dir(pending)
                os.rename(pending, target)
                _fsync_dir(self.root)
            finally:
                if pending.exists():
                    self._remove_owned(pending, ident, pending=True)
            try:
                self._prune()
            except OSError as exc:
                warnings.warn(
                    f"Checkpoint published but retention failed: {exc}", RuntimeWarning, stacklevel=2
                )
            return target

    def load_latest(self, *, map_location: str | torch.device = "cpu") -> dict:
        """Load the newest intact checkpoint with restricted deserialization."""
        state = self.load_latest_or_none(map_location=map_location)
        if state is None:
            raise CheckpointError("No recoverable checkpoint: no published checkpoints")
        return state

    def load_latest_or_none(self, *, map_location: str | torch.device = "cpu") -> dict | None:
        """Return None for an empty store, and fail if published copies are invalid."""
        self.loaded_digest = None
        if not os.path.lexists(self.root):
            return None
        if not _directory(self.root):
            raise CheckpointError(f"Checkpoint root is not a directory: {self.root}")
        if not os.path.lexists(self.root / _LOCK):
            if (
                os.path.lexists(self.root / _RUN)
                or self._candidates()
                or any(_PENDING.fullmatch(p.name) for p in self.root.iterdir())
            ):
                raise CheckpointError("Checkpoint store is missing its lock")
            return None
        with self._lock(write=False):
            # A crash can occur after lock creation but before identity publication.
            if not os.path.lexists(self.root / _RUN):
                if self._candidates() or any(_PENDING.fullmatch(p.name) for p in self.root.iterdir()):
                    raise CheckpointError("Checkpoint store has no run identity")
                return None
            self._identity(initialize=False)
            failures = []
            for path in self._candidates():
                try:
                    manifest = self._manifest(path)
                    with _open_read(path / "state.pt") as stream:
                        self._verify_payload(stream, manifest)
                        state = torch.load(stream, map_location=map_location, weights_only=True)
                    _validate_state(state, self.run_fingerprint, manifest["step"])
                    self.loaded_digest = manifest["sha256"]
                    return state
                except CheckpointMismatch:
                    raise
                except Exception as exc:
                    failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
                    warnings.warn(
                        f"Skipping invalid checkpoint {path.name}: {exc}", RuntimeWarning, stacklevel=2
                    )
            if failures:
                raise CheckpointError(f"No recoverable checkpoint: {'; '.join(failures)}")
            return None


class CheckpointWriter:
    """At most one staged snapshot in the background. Never acknowledge before fsync."""

    def __init__(self, store: CheckpointStore, *, background: bool, initial: int):
        self.store = store
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint") if background else None
        )
        self.pending = None
        self.durable_step = initial

    def poll(self, *, wait=False):
        if self.pending is None:
            return
        step, future = self.pending
        if not wait and not future.done():
            return
        self.pending = None
        future.result()
        self.durable_step = step

    def save(self, *, final=False, **fields):
        # Backpressure before staging the next independent CPU copy.
        self.poll(wait=True)
        if self.pool is None or final:
            self.store.save(**fields)
            self.durable_step = fields["step"]
        else:
            staged = self.store._stage(**fields)
            self.pending = staged["step"], self.pool.submit(self.store._publish, staged)

    def close(self):
        try:
            self.poll(wait=True)
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)

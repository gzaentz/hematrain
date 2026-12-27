"""Confined, seekable JSONL input and deterministic distributed batch streams."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from array import array
from bisect import bisect_right
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterator, Sequence

import torch

from .progress import progressed


class DataError(ValueError):
    """An input file, record, or tokenizer cannot be used for training."""


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _parts(name: str) -> tuple[str, ...]:
    if not isinstance(name, str) or not name or "\\" in name:
        raise DataError("shard names must be nonempty relative POSIX paths")
    parts = tuple(name.split("/"))
    if any(part in ("", ".", "..") or "\x00" in part for part in parts):
        raise DataError(f"unsafe shard path {name!r}")
    return parts


@dataclass
class _Shard:
    name: str
    offsets: array
    identity: tuple[int, ...]
    digest: bytes


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_: str) -> None:
    raise ValueError("non-finite JSON number")


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


class JsonlDataset:
    """Index named regular files below an anchored directory without retaining text.

    Close explicitly or use as a context manager. The root is trusted. Shard
    components cannot be symlinks. Indexing reads every byte to fingerprint it.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        shards: Sequence[str],
        *,
        max_line_bytes: int = 8 * 1024 * 1024,
        indexer: str | None = None,
    ):
        self.max_line_bytes = _integer(max_line_bytes, "max_line_bytes", 1)
        self.indexer = indexer
        if indexer and self.max_line_bytes != 8 * 1024 * 1024:
            raise DataError("native indexer requires the default 8 MiB line limit")
        if isinstance(shards, (str, bytes)) or not shards:
            raise DataError("shards must be a nonempty sequence of relative paths")
        names = list(shards)
        for name in names:
            _parts(name)
        if len(set(names)) != len(names):
            raise DataError("duplicate shard path")
        if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
            raise DataError("safe shard reads require O_NOFOLLOW and O_DIRECTORY")
        self._cache_lock = Lock()
        self._handles: OrderedDict[str, int] = OrderedDict()
        self._root_fd: int | None = None
        self._shards: list[_Shard] = []
        self._ends: list[int] = []
        try:
            self._root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            digest = hashlib.sha256(b"hematrain-jsonl-v1\0")
            total = 0
            for name in names:
                shard = self._index(name)
                progressed()
                self._shards.append(shard)
                total += len(shard.offsets) - 1
                self._ends.append(total)
                encoded_name = name.encode("utf-8")
                digest.update(len(encoded_name).to_bytes(8, "big"))
                digest.update(encoded_name)
                digest.update(shard.digest)
            self.fingerprint = digest.hexdigest()
        except OSError as exc:
            self.close()
            raise DataError(f"cannot open dataset root or shard: {exc.strerror}") from exc
        except BaseException:
            self.close()
            raise

    def _open(self, name: str) -> int:
        if self._root_fd is None:
            raise DataError("dataset is closed")
        parts = _parts(name)
        directory = os.dup(self._root_fd)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise DataError(f"{name}: shard must be a regular file")
            return fd
        except OSError as exc:
            raise DataError(f"{name}: cannot safely open shard: {exc.strerror}") from exc
        finally:
            os.close(directory)

    def _index(self, name: str) -> _Shard:
        offsets = array("Q", [0])
        digest = hashlib.sha256()
        with os.fdopen(self._open(name), "rb") as file:
            before = _identity(os.fstat(file.fileno()))
            if self.indexer is not None:
                offsets = self._native_offsets(name, file, digest)
                if _identity(os.fstat(file.fileno())) != before or offsets[-1] != before[2]:
                    raise DataError(f"{name}: inconsistent native index or changed shard")
                return _Shard(name, offsets, before, digest.digest())
            while True:
                line = file.readline(self.max_line_bytes + 1)
                if not line:
                    break
                line_number = len(offsets)
                if len(line) > self.max_line_bytes:
                    raise DataError(f"{name}:{line_number}: line exceeds max_line_bytes")
                if not line.strip():
                    raise DataError(f"{name}:{line_number}: blank JSONL line")
                digest.update(line)
                if (offsets[-1] >> 20) != ((offsets[-1] + len(line)) >> 20):
                    progressed()
                offsets.append(offsets[-1] + len(line))
            if _identity(os.fstat(file.fileno())) != before:
                raise DataError(f"{name}: shard changed while indexing")
        return _Shard(name, offsets, before, digest.digest())

    def _native_offsets(self, name, file, digest):
        # The child receives bytes only. Keep the offset spool off the pipe to
        # avoid backpressure deadlocks on many short records. Hash in the same pass.
        with tempfile.TemporaryFile() as spool:
            with subprocess.Popen(
                [self.indexer, "index"], stdin=subprocess.PIPE, stdout=spool, env={}, close_fds=True
            ) as child:
                try:
                    with child.stdin:
                        while block := file.read(1 << 20):
                            digest.update(block)
                            child.stdin.write(block)
                            progressed()
                except BrokenPipeError as exc:
                    raise DataError(f"{name}: native indexer rejected stream") from exc
                if child.wait():
                    raise DataError(f"{name}: native indexer failed")
            size = spool.tell()
            if not size or size % 8:
                raise DataError(f"{name}: incomplete index")
            spool.seek(0)
            offsets = array("Q")
            offsets.fromfile(spool, size // 8)
            if sys.byteorder != "little":
                offsets.byteswap()
            if offsets[0] != 0:
                raise DataError(f"{name}: invalid index header")
            return offsets

    def __len__(self) -> int:
        return self._ends[-1]

    def location(self, index: int) -> str:
        _integer(index, "index")
        if index >= len(self):
            raise IndexError(index)
        which = bisect_right(self._ends, index)
        start = self._ends[which - 1] if which else 0
        return f"{self._shards[which].name}:{index - start + 1}"

    def _confirm_metadata(self, shard, current, location):
        # A provenance attribute or permission change can update ctime alone.
        # A writer could also restore mtime after changing bytes. Re-open the
        # anchored path and verify every byte before accepting that change.
        if current[:-1] != shard.identity[:-1]:
            raise DataError(f"{location}: shard changed since indexing")
        with self._cache_lock:
            fd = self._open(shard.name)
        with os.fdopen(fd, "rb") as file:
            if _identity(os.fstat(fd)) != current:
                raise DataError(f"{location}: shard changed since indexing")
            digest = hashlib.sha256()
            remaining = current[2]
            while remaining:
                chunk = file.read(min(1 << 20, remaining))
                if not chunk:
                    raise DataError(f"{location}: shard truncated during verification")
                digest.update(chunk)
                remaining -= len(chunk)
                progressed()
            if digest.digest() != shard.digest or _identity(os.fstat(fd)) != current:
                raise DataError(f"{location}: shard changed since indexing")
        shard.identity = current

    def _read(self, shard, offset, length, location):
        # Reuse verified descriptors across random reads. Duplicate before
        # releasing the lock so another reader can evict or close a shard.
        with self._cache_lock:
            if self._root_fd is None:
                raise DataError("dataset is closed")
            if shard.name in self._handles:
                self._handles.move_to_end(shard.name)
            else:
                if len(self._handles) >= 16:
                    os.close(self._handles.popitem(last=False)[1])
                self._handles[shard.name] = self._open(shard.name)
            fd = os.dup(self._handles[shard.name])
        try:
            for _ in range(2):
                before = _identity(os.fstat(fd))
                if before != shard.identity:
                    self._confirm_metadata(shard, before, location)
                line = os.pread(fd, length, offset)
                if len(line) == length and _identity(os.fstat(fd)) == before:
                    return line
            raise DataError(f"{location}: shard changed while reading")
        finally:
            os.close(fd)

    def __getitem__(self, index: int) -> dict[str, Any]:
        location = self.location(index)
        which = bisect_right(self._ends, index)
        local = index - (self._ends[which - 1] if which else 0)
        shard = self._shards[which]
        length = shard.offsets[local + 1] - shard.offsets[local]
        try:
            line = self._read(shard, shard.offsets[local], length, location)
            record = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=_object,
                parse_constant=_constant,
                parse_float=_float,
            )
        except json.JSONDecodeError as exc:
            raise DataError(f"{location}: invalid JSON at column {exc.colno}: {exc.msg}") from exc
        except (UnicodeError, ValueError, RecursionError) as exc:
            if isinstance(exc, DataError):
                raise
            raise DataError(f"{location}: invalid UTF-8 or JSON ({type(exc).__name__})") from exc
        except OSError as exc:
            raise DataError(f"{location}: cannot read shard: {exc.strerror}") from exc
        if not isinstance(record, dict):
            raise DataError(f"{location}: JSON record must be an object")
        return record

    def close(self) -> None:
        with self._cache_lock:
            while self._handles:
                os.close(self._handles.popitem()[1])
            if self._root_fd is not None:
                os.close(self._root_fd)
                self._root_fd = None

    def __enter__(self) -> JsonlDataset:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_root_fd", None) is not None:
            self.close()


class _Permutation:
    """A keyed, cycle-walked Feistel permutation of [0, size)."""

    def __init__(self, size: int, seed: int, epoch: int):
        self.size = size
        self.bits = max(1, ((size - 1).bit_length() + 1) // 2)
        self.mask = (1 << self.bits) - 1
        self.key = hashlib.sha256(f"hematrain-permutation-v1:{seed}:{epoch}".encode()).digest()

    def __call__(self, position: int) -> int:
        if self.size <= 1:
            return position
        value = position
        while True:
            left, right = value >> self.bits, value & self.mask
            for round_number in range(6):
                block = bytes([round_number]) + right.to_bytes(8, "big")
                mixed = int.from_bytes(
                    hashlib.blake2b(block, key=self.key, digest_size=8).digest(), "big"
                )
                left, right = right, left ^ (mixed & self.mask)
            value = (left << self.bits) | right
            if value < self.size:
                return value


class BatchStream:
    """Tokenize seekable records in global position order, optionally ahead of consumption.

    Each yielded batch includes positions and a next_cursor shared by all ranks
    that participate in that global batch. Use drop_last=True for synchronous DDP.
    """

    def __init__(
        self,
        dataset: JsonlDataset,
        tokenizer: Any,
        *,
        mode: str,
        max_length: int,
        batch_size: int,
        seed: int = 0,
        prefetch: int = 0,
    ):
        if mode not in ("sft", "grpo"):
            raise ValueError("mode must be 'sft' or 'grpo'")
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_length = _integer(max_length, "max_length", 3 if mode == "sft" else 1)
        self.batch_size = _integer(batch_size, "batch_size", 1)
        self.seed = _integer(seed, "seed")
        self.prefetch = _integer(prefetch, "prefetch")
        self.bos = self._token_id("bos_token_id", optional=True)
        self.eos = self._token_id("eos_token_id", optional=mode != "sft")
        self.pad = self._token_id("pad_token_id", optional=True)
        if self.pad is None:
            self.pad = self.eos
        if self.pad is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        if not callable(getattr(tokenizer, "encode", None)):
            raise ValueError("tokenizer must implement encode(text, add_special_tokens=False)")

    def _token_id(self, name: str, *, optional: bool) -> int | None:
        value = getattr(self.tokenizer, name, None)
        if value is None and optional:
            return None
        value = _integer(value, f"tokenizer.{name}")
        if value > 2**63 - 1:
            raise ValueError(f"tokenizer.{name} exceeds int64")
        return value

    def _encode(self, text: str, location: str) -> list[int]:
        try:
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
        except Exception as exc:
            raise DataError(f"{location}: tokenizer failed ({type(exc).__name__})") from exc
        if not isinstance(tokens, list) or any(
            isinstance(t, bool) or not isinstance(t, int) or not 0 <= t <= 2**63 - 1 for t in tokens
        ):
            raise DataError(
                f"{location}: tokenizer.encode must return a list of nonnegative int64 values"
            )
        return tokens

    def _prompt(self, text: str, location: str) -> list[int]:
        tokens = self._encode(text, location)
        if self.bos is not None:
            tokens = [self.bos] + tokens
        if not tokens:
            raise DataError(f"{location}: prompt encodes to no tokens; provide a prompt or BOS")
        return tokens

    def _clip_prompt(self, tokens: list[int], limit: int) -> list[int]:
        if len(tokens) <= limit:
            return tokens
        # Preserve an explicitly inserted BOS when there is room for recent context.
        if self.bos is not None and limit >= 2:
            return [tokens[0]] + tokens[-(limit - 1) :]
        return tokens[-limit:]

    def _example(self, index: int) -> tuple[list[int], list[int] | str]:
        location = self.dataset.location(index)
        record = self.dataset[index]

        def field(name: str) -> str:
            value = record.get(name)
            if not isinstance(value, str):
                raise DataError(f"{location}: {name!r} must be a string")
            return value

        if self.mode == "grpo":
            prompt = self._prompt(field("prompt"), location)
            return self._clip_prompt(prompt, self.max_length), field("answer")
        if "text" in record:
            if "prompt" in record or "response" in record:
                raise DataError(f"{location}: choose text or prompt/response, not both")
            content = self._encode(field("text"), location)
            if not content:
                raise DataError(f"{location}: text encodes to no tokens")
            prefix = [self.bos] if self.bos is not None else []
            tokens = prefix + content[: self.max_length - len(prefix) - 1] + [self.eos]
            return tokens, tokens.copy()
        prompt = self._prompt(field("prompt"), location)
        response = self._encode(field("response"), location)
        if not response:
            raise DataError(f"{location}: response encodes to no tokens")
        # Reserve one context token and EOS. Keep the start of an overlong response.
        response = response[: self.max_length - 2]
        prompt = self._clip_prompt(prompt, self.max_length - len(response) - 1)
        tokens = prompt + response + [self.eos]
        return tokens, [-100] * len(prompt) + response + [self.eos]

    def _collate(self, indices: list[int], positions: list[int], next_cursor: int) -> dict[str, Any]:
        examples = [self._example(index) for index in indices]
        width = max(len(tokens) for tokens, _ in examples)
        input_ids = torch.full((len(examples), width), self.pad, dtype=torch.long)
        attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
        labels = (
            torch.full((len(examples), width), -100, dtype=torch.long) if self.mode == "sft" else None
        )
        answers = []
        for row, (tokens, target) in enumerate(examples):
            start = width - len(tokens) if self.mode == "grpo" else 0
            stop = start + len(tokens)
            input_ids[row, start:stop] = torch.tensor(tokens, dtype=torch.long)
            attention_mask[row, start:stop] = 1
            if labels is not None:
                labels[row, start:stop] = torch.tensor(target, dtype=torch.long)
            else:
                answers.append(target)
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "positions": positions,
            "next_cursor": next_cursor,
        }
        if labels is not None:
            result["labels"] = labels
        else:
            result["answers"] = answers
        return result

    def batches(
        self, *, epoch: int, cursor: int = 0, rank: int = 0, world_size: int = 1, drop_last: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Yield batches starting at a global example position.

        The rank receives positions cursor + rank, cursor + rank + world_size,
        and so on. Checkpoint next_cursor only after all ranks finish the batch.
        Close the generator before closing the dataset when prefetch is enabled.
        """
        _integer(epoch, "epoch")
        _integer(cursor, "cursor")
        _integer(world_size, "world_size", 1)
        _integer(rank, "rank")
        if rank >= world_size:
            raise ValueError("rank must be less than world_size")
        size = len(self.dataset)
        if cursor > size:
            raise ValueError("cursor exceeds dataset size")
        permutation = _Permutation(size, self.seed, epoch)
        group_size = self.batch_size * world_size

        def groups() -> Iterator[tuple[list[int], list[int], int]]:
            for start in range(cursor, size, group_size):
                end = min(start + group_size, size)
                if drop_last and end - start < group_size:
                    return
                positions = list(range(start + rank, end, world_size))
                if positions:
                    yield [permutation(p) for p in positions], positions, end

        if not self.prefetch:
            for group in groups():
                yield self._collate(*group)
            return
        # One trusted thread, with at most prefetch+1 batches submitted.
        queue = deque()
        iterator = iter(groups())
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hematrain-input") as pool:
            try:
                for _ in range(self.prefetch + 1):
                    group = next(iterator, None)
                    if group is None:
                        break
                    queue.append(pool.submit(self._collate, *group))
                while queue:
                    yield queue.popleft().result()
                    group = next(iterator, None)
                    if group is not None:
                        queue.append(pool.submit(self._collate, *group))
            finally:
                for future in queue:
                    future.cancel()

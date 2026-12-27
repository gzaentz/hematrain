import json
import os
from contextlib import closing

import pytest
import torch

from hematrain.data import BatchStream, DataError, JsonlDataset, _Permutation


class ToyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) + 10 for c in text]


def write_shard(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def rows(n):
    return [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(n)]


def stream(dataset, **kwargs):
    return BatchStream(dataset, ToyTokenizer(), mode="sft", max_length=12, batch_size=2, **kwargs)


def test_permutation_is_bijection_and_epoch_dependent():
    for n in range(1, 140):
        assert sorted(_Permutation(n, 42, 0)(i) for i in range(n)) == list(range(n))
    first = [_Permutation(50, 42, 0)(i) for i in range(50)]
    assert first == [_Permutation(50, 42, 0)(i) for i in range(50)]
    assert first != [_Permutation(50, 42, 1)(i) for i in range(50)]


def test_fingerprint_and_random_access(tmp_path):
    write_shard(tmp_path / "a", rows(2))
    write_shard(tmp_path / "b", rows(3))
    (tmp_path / "empty").write_bytes(b"")
    with JsonlDataset(tmp_path, ["empty", "a", "b"]) as data:
        assert len(data) == 5
        assert data[3] == rows(3)[1]
        assert data.location(2) == "b:1"
        fingerprint = data.fingerprint
    with pytest.raises(DataError, match="closed"):
        data[0]
    with JsonlDataset(tmp_path, ["empty", "a", "b"]) as data:
        assert data.fingerprint == fingerprint
    with JsonlDataset(tmp_path, ["b", "a", "empty"]) as data:
        assert data.fingerprint != fingerprint
    write_shard(tmp_path / "a", [{"text": "changed"}])
    with JsonlDataset(tmp_path, ["empty", "a", "b"]) as data:
        assert data.fingerprint != fingerprint


def test_distributed_positions_and_world_size_change(tmp_path):
    write_shard(tmp_path / "data", rows(23))
    with JsonlDataset(tmp_path, ["data"]) as data:
        batches = [
            list(stream(data, seed=19).batches(epoch=4, rank=r, world_size=3, drop_last=True))
            for r in range(3)
        ]
        assert [len(b) for b in batches] == [3, 3, 3]
        all_positions = [p for rank in batches for batch in rank for p in batch["positions"]]
        assert sorted(all_positions) == list(range(18))
        assert all(rank[-1]["next_cursor"] == 18 for rank in batches)
        # Resume after the first global batch using two ranks instead of three.
        cursor = batches[0][0]["next_cursor"]
        resumed = [
            list(stream(data, seed=19).batches(epoch=4, cursor=cursor, rank=r, world_size=2))
            for r in range(2)
        ]
        rest = [p for rank in resumed for batch in rank for p in batch["positions"]]
        assert sorted(rest) == list(range(6, 23))
        assert [rank[-1]["next_cursor"] for rank in resumed] == [23, 22]
        # A changed global batch size may leave a dropped tail.
        dropped = [
            list(stream(data).batches(epoch=4, cursor=6, rank=r, world_size=2, drop_last=True))
            for r in range(2)
        ]
        assert [batch["next_cursor"] for batch in dropped[0]] == [10, 14, 18, 22]


def test_sft_masks_prompt_and_padding_and_clips(tmp_path):
    write_shard(
        tmp_path / "data",
        [
            {"prompt": "abcdefghi", "response": "xyz"},
            {"text": "a"},
        ],
    )
    with JsonlDataset(tmp_path, ["data"]) as data:
        batch = next(stream(data).batches(epoch=0))
    assert batch["input_ids"].device.type == "cpu"
    assert batch["input_ids"].dtype == torch.long
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    rows_by_pos = [_Permutation(2, 0, 0)(p) for p in batch["positions"]]
    pair = rows_by_pos.index(0)
    text = rows_by_pos.index(1)
    assert batch["input_ids"][pair].tolist() == [1] + [ord(c) + 10 for c in "cdefghi"] + [
        ord(c) + 10 for c in "xyz"
    ] + [2]
    assert batch["labels"][pair].tolist() == [-100] * 8 + [ord(c) + 10 for c in "xyz"] + [2]
    assert batch["input_ids"][text].tolist()[:3] == [1, ord("a") + 10, 2]
    assert batch["labels"][text].tolist()[3:] == [-100] * 9
    assert batch["attention_mask"][text].tolist() == [1] * 3 + [0] * 9


def test_grpo_left_padding_and_answers(tmp_path):
    write_shard(tmp_path / "data", [{"prompt": "abcde", "answer": "A"}, {"prompt": "a", "answer": "B"}])
    with JsonlDataset(tmp_path, ["data"]) as data:
        batch = next(
            BatchStream(data, ToyTokenizer(), mode="grpo", max_length=4, batch_size=2).batches(epoch=1)
        )
    assert "labels" not in batch
    row = batch["answers"].index("B")
    assert batch["input_ids"][row].tolist() == [0, 0, 1, ord("a") + 10]
    assert batch["attention_mask"][row].tolist() == [0, 0, 1, 1]
    row = batch["answers"].index("A")
    assert batch["input_ids"][row].tolist() == [1, ord("c") + 10, ord("d") + 10, ord("e") + 10]


def test_prefetch_matches_sync_and_can_close_early(tmp_path):
    write_shard(tmp_path / "data", rows(11))
    with JsonlDataset(tmp_path, ["data"]) as data:
        expected = list(stream(data).batches(epoch=5))
        actual = list(stream(data, prefetch=2).batches(epoch=5))
        for a, b in zip(actual, expected, strict=True):
            for key in ("input_ids", "attention_mask", "labels"):
                assert torch.equal(a[key], b[key])
            assert a["positions"] == b["positions"]
            assert a["next_cursor"] == b["next_cursor"]
        with closing(stream(data, prefetch=2).batches(epoch=5)) as iterator:
            next(iterator)


@pytest.mark.parametrize("name", ["../secret", "/etc/passwd", "a/../b", "./x", "a//b", "a\\b"])
def test_rejects_unsafe_paths(tmp_path, name):
    with pytest.raises(DataError, match="unsafe|relative"):
        JsonlDataset(tmp_path, [name])


def test_rejects_symlinks_and_nonregular_files(tmp_path):
    (tmp_path / "real").mkdir()
    write_shard(tmp_path / "real" / "file", rows(1))
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "file")
    for name in ("alias/file", "link", "real"):
        with pytest.raises(DataError):
            JsonlDataset(tmp_path, [name])
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(DataError, match="regular"):
        JsonlDataset(tmp_path, ["fifo"])


def test_mutated_file_is_not_silently_read(tmp_path):
    path = tmp_path / "data"
    write_shard(path, rows(1))
    with JsonlDataset(tmp_path, ["data"]) as data:
        write_shard(path, [{"text": "different"}])
        with pytest.raises(DataError, match="changed"):
            data[0]


def test_malformed_records_and_line_bounds(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b'{"text": 1}\n')
    with JsonlDataset(tmp_path, ["data"]) as data:
        with pytest.raises(DataError, match="data:1: 'text' must be a string"):
            next(stream(data).batches(epoch=0))
    for content in (
        b'{"text": "\xff"}\n',
        b'{"text": 1, "text": 2}\n',
        b'{"text": NaN}\n',
        b'{"text": "x", "extra": 1e999}\n',
        b"[]\n",
        b"{bad}\n",
    ):
        path.write_bytes(content)
        with JsonlDataset(tmp_path, ["data"]) as data:
            with pytest.raises(DataError, match="data:1"):
                data[0]
    path.write_bytes(b"\n")
    with pytest.raises(DataError, match="blank"):
        JsonlDataset(tmp_path, ["data"])
    path.write_bytes(b"x" * 10)
    with pytest.raises(DataError, match="max_line_bytes"):
        JsonlDataset(tmp_path, ["data"], max_line_bytes=9)


def test_validation_and_prefetch_errors(tmp_path):
    write_shard(tmp_path / "data", [{"prompt": "a", "response": ""}])
    with JsonlDataset(tmp_path, ["data"]) as data:
        with pytest.raises(DataError, match="response encodes to no tokens"):
            next(stream(data, prefetch=1).batches(epoch=0))
        for kwargs in ({"rank": 1}, {"cursor": 2}, {"world_size": 0}, {"epoch": -1}):
            arguments = {"epoch": 0, **kwargs}
            with pytest.raises(ValueError):
                list(stream(data).batches(**arguments))


def test_bounded_reader_cache_and_close(tmp_path):
    names = [f"{i}.jsonl" for i in range(19)]
    for name in names:
        write_shard(tmp_path / name, [{"text": name}])
    with JsonlDataset(tmp_path, names) as data:
        for i in [*range(len(names)), 0, 1]:
            assert data[i]["text"] == names[i]
        assert len(data._handles) == 16
        write_shard(tmp_path / names[1], [{"text": "changed since the descriptor was cached"}])
        with pytest.raises(DataError, match="changed"):
            data[1]
    assert len(data._handles) == 0
    with pytest.raises(DataError, match="closed"):
        data[0]


def test_io_watchdog_reports_reads_and_throttles(tmp_path, monkeypatch):
    from hematrain import progress
    from hematrain.model import directory_digest

    clock = [101.0]
    events = []
    monkeypatch.setattr(progress, "_last_report", 0.0)
    monkeypatch.setattr(progress, "time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    monkeypatch.setattr(progress, "pulse", lambda: events.append(clock[0]))
    (tmp_path / "tokenizer.json").write_bytes(b"{}" * 700_000)
    directory_digest(str(tmp_path))
    assert events == [101.0]
    clock[0] += 2
    (tmp_path / "train.jsonl").write_bytes(b"{}" + (b" " * (1 << 20)) + b"\n")
    with JsonlDataset(tmp_path, ["train.jsonl"]) as data:
        assert len(data) == 1
    assert events == [101.0, 103.0]


@pytest.mark.parametrize("native", [True, False])
def test_metadata_recheck_reopens_and_hashes_entire_shard(tmp_path, native):
    from time import sleep

    path = tmp_path / "data"
    path.write_bytes(b'{"text":"aa"}\n{"text":"bb"}\n')
    launcher = "bin/hematrain" if native else None
    original = path.stat()
    with JsonlDataset(tmp_path, ["data"], indexer=launcher) as data:
        assert data[0]["text"] == "aa"
        sleep(0.01)  # allow the filesystem timestamp to advance
        path.chmod(0o600 if original.st_mode & 0o044 else 0o640)
        assert path.stat().st_ctime_ns != original.st_ctime_ns
        assert data[0]["text"] == "aa"
        assert data._shards[0].identity[-1] == path.stat().st_ctime_ns
        sleep(0.01)
        path.write_bytes(b'{"text":"aa"}\n{"text":"cc"}\n')
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        # The requested record itself has not changed.
        with pytest.raises(DataError, match="changed"):
            data[0]


def test_recheck_does_not_adopt_replaced_path(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b'{"text":"aa"}\n')
    with JsonlDataset(tmp_path, ["data"]) as data:
        assert data[0]["text"] == "aa"
        path.rename(tmp_path / "old")
        path.write_bytes(b'{"text":"aa"}\n')
        (tmp_path / "old").chmod(0o600)
        with pytest.raises(DataError, match="changed"):
            data[0]

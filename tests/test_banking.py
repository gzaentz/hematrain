"""Benchmark checks do not need a model download or the BANKING77 dataset."""

import csv
import hashlib
import json
import sys
from collections import Counter

import pytest

from benchmarks import banking, pretrained


def fixture_rows(prefix, count):
    return [
        {"category": c, "text": f" {prefix} {i}  {c} "} for c in banking.CLASSES for i in range(count)
    ]


def test_selection_is_balanced_disjoint_and_stable_under_train_reordering():
    train = fixture_rows("train", 80)
    test = fixture_rows("test", 40)
    rows = banking._partition(train, test)
    assert rows == banking._partition(reversed(train), test)
    assert tuple(map(len, rows)) == banking.SIZES
    seen = set()
    for split, per_class in zip(rows, (48, 8, 40), strict=True):
        assert Counter(letter for letter, _ in split) == dict.fromkeys("ABCD", per_class)
        for _, text in split:
            assert text == " ".join(text.split()) and text not in seen
            seen.add(text)
    assert [s for _, s in rows[-1]] == [" ".join(t["text"].split()) for t in test]


def test_reject_overlapping_rows_and_incomplete_classes():
    train = fixture_rows("train", 80)
    test = fixture_rows("test", 40)
    with pytest.raises(ValueError, match="class size"):
        banking._partition(train, test[:-1])
    test[-1]["text"] = train[0]["text"].upper().strip()
    with pytest.raises(ValueError, match="repeated"):
        banking._partition(train, test)


def test_loader_requires_exact_source_bytes(tmp_path, monkeypatch):
    (tmp_path / "categories.json").write_text(json.dumps(banking.CLASSES))
    for name, n in [("train", 80), ("test", 40)]:
        with (tmp_path / (name + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["category", "text"])
            writer.writeheader()
            writer.writerows(fixture_rows(name, n))
    for name in banking.HASHES:
        monkeypatch.setitem(
            banking.HASHES, name, hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        )
    assert tuple(map(len, banking.load(tmp_path))) == banking.SIZES
    (tmp_path / "test.csv").write_text("category,text\n")
    with pytest.raises(ValueError, match="test.csv"):
        banking.load(tmp_path)


@pytest.mark.parametrize("extra", [[], ["--sft-window", "4", "--fp16"]])
def test_rate_override_requires_local_updates(extra, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["bench", "--model", "m", "--out", "t", "--outer-lr", "0.2", *extra]
    )
    with pytest.raises(SystemExit) as exc:
        pretrained.main()
    assert exc.value.code == 2

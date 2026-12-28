"""A fixed four-intent slice of PolyAI BANKING77 for independent evaluation.

See benchmarks/README.md for attribution and acquisition. No upstream data is
included. The training subset and split order are independent of optimizer seed.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
HASHES = {
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
CLASSES = ("card_arrival", "card_linking", "exchange_rate", "card_payment_wrong_exchange_rate")
SIZES = (192, 32, 160)
SFT_SHA256 = "047af85cb2614eccf4f938156e06d4928b916de2c69ace4c54ee8e0fcc167234"


def _partition(training, testing):
    seen = set()
    splits = ([], [], [])

    def collect(rows, groups):
        for row in rows:
            category = row["category"]
            if category not in groups:
                continue
            text = " ".join(row["text"].split())
            key = text.casefold()
            if not text or key in seen:
                raise ValueError("blank or repeated BANKING77 example across selected rows")
            seen.add(key)
            groups[category].append(text)
        return groups

    train = collect(training, {c: [] for c in CLASSES})
    test = collect(testing, {c: [] for c in CLASSES})
    for label, category in zip("ABCD", CLASSES, strict=True):
        if len(train[category]) < 56 or len(test[category]) != 40:
            raise ValueError("unexpected BANKING77 class size")
        ordered = sorted(train[category], key=lambda text: hashlib.sha256(text.encode()).digest())
        for split, texts in zip(splits, (ordered[:48], ordered[48:56], test[category]), strict=True):
            split.extend((label, text) for text in texts)
    return splits


def load(path: Path):
    for name, expected in HASHES.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"expected BANKING77 {name} at {REVISION}")
    if tuple(json.loads((path / "categories.json").read_bytes())[:4]) != CLASSES:
        raise ValueError("unexpected BANKING77 label order")
    with (
        (path / "train.csv").open(encoding="utf-8", newline="") as training,
        (path / "test.csv").open(encoding="utf-8", newline="") as testing,
    ):
        return _partition(csv.DictReader(training), csv.DictReader(testing))

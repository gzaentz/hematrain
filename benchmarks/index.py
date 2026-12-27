"""Time the actual Blood/Python JSONL index construction with identical input."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path


def prepare(root, rows):
    paths = []
    for shard in range(4):
        path = root / f"part-{shard}.jsonl"
        with path.open("wb") as f:
            for n in range(rows):
                # Vary offsets, line endings and UTF-8 byte widths. Include
                # records which cross pipe boundaries and no final newline.
                record = {
                    "prompt": f"Classify ticket {n:06} " + "café " * (n % 17),
                    "response": f"{shard}",
                }
                f.write(json.dumps(record, ensure_ascii=False).encode())
                if n + 1 != rows:
                    f.write(b"\r\n" if n % 13 == 0 else b"\n")
        paths.append(path.name)
    return paths


def compare(root, shards, binary, repeats):
    from hematrain.data import JsonlDataset

    size = sum((root / name).stat().st_size for name in shards)
    times = {"python": [], "blood": []}
    reference = None
    engines = {"python": None, "blood": str(binary.resolve(strict=True))}
    for trial in range(repeats + 1):
        # A preflight pass for each backend warms the file cache. Offset
        # comparisons use typed arrays after the timer, outside the dataset.
        for kind in ("python", "blood") if trial % 2 else ("blood", "python"):
            start = time.perf_counter()
            with JsonlDataset(root, shards, indexer=engines[kind]) as data:
                seconds = time.perf_counter() - start
                checked = (len(data), data.fingerprint, [s.offsets for s in data._shards])
                if reference is None:
                    reference = checked
                if checked != reference:
                    raise RuntimeError("record count, fingerprint or index boundaries differ")
                if trial:
                    times[kind].append(seconds)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "shards": len(shards),
        "bytes": size,
        "rows": reference[0],
        "dataset_fingerprint": reference[1],
        "compared_boundaries_per_index": sum(len(part) for part in reference[2]),
        "trials": repeats,
        "seconds": times,
        "median_mib_per_second": {
            kind: statistics.median(size / (1024**2 * sec) for sec in runs)
            for kind, runs in times.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    parser.add_argument("--rows-per-shard", type=int, default=131072)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(args.rows_per_shard, args.repeats) < 1:
        parser.error("rows and repeats must be positive")
    with tempfile.TemporaryDirectory(prefix="hematrain-index-") as temp:
        root = Path(temp)
        shards = prepare(root, args.rows_per_shard)
        result = compare(root, shards, args.launcher, args.repeats)
    if result["rows"] != 4 * args.rows_per_shard:
        raise RuntimeError("index did not cover the corpus")
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["median_mib_per_second"], indent=2))


if __name__ == "__main__":
    main()

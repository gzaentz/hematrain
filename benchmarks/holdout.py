"""Evaluate every exported two-guest policy on unused BANKING77 examples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean

from . import banking, guest, online
from .compare import write_new
from .pretrained import DIGESTS, _record, directory_identity, public_splits, read_model

SIZES = (97, 83, 56, 111)
SHA = "94132397ae7b1cd3b9e92c7762230cd4ff605afd9f7e9bcf9acc2ddcea2eb4eb"
FILES = {48: "vm-online-48", 144: "vm-online"}
# PEFT 0.22 serializes the two target modules from a set, in either order.
# The files otherwise match the verified Linux SFT export byte for byte.
CONFIGS = {
    "df24dbf0b3bcbe66484df0c1637dd4799f0a785916c3bb228fb4955a1a0fe7cc",
    "c9b7e85478a9486f44e8cad00780254d11ee5630f7e2ab81a635b4ccac9ee1d4",
}


def check(valid, label):
    if not valid:
        raise ValueError(f"policy holdout: {label}")


def reserved(path):
    # load verifies all three upstream files and rejects normalized duplicates.
    used = {s.casefold() for group in banking.load(path) for _, s in group}
    groups = {name: [] for name in banking.CLASSES}
    with (path / "train.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = " ".join(row["text"].split())
            if row["category"] in groups and text.casefold() not in used:
                groups[row["category"]].append(text)
    check(tuple(map(len, groups.values())) == SIZES, "reserve sizes")
    rows = [
        _record(2, label, text)
        for label, group in zip("ABCD", groups.values(), strict=True)
        for text in group
    ]
    check(len({x["prompt"].casefold() for x in rows}) == sum(SIZES), "duplicate prompt")
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    check(hashlib.sha256(payload).hexdigest() == SHA, "reserve order or prompt changed")
    return rows


def exports(runs):
    """Derive each lab path from a fixed parent or a checked run identifier."""
    for step in FILES:
        data = runs[step]
        online.summarize(data)
        check(data["parent"]["manifest"]["step"] == step, "unexpected parent")
        yield f"{step}-parent", online.PARENTS[step], data["parent"]
        run = re.fullmatch(
            r"/mnt/ht/online-([0-9a-f]{32})-ht-42/adapter-000000000008",
            data["trials"][0]["hematrain"]["done"]["adapter"],
        )
        check(run, "unexpected experiment path")
        for pair in data["trials"]:
            for arm in online.ARMS:
                seed = pair["seed"]
                native = arm == "hematrain"
                dest = online.trial(seed, native, run[1], step)["output"]
                if native:
                    dest += "/adapter-000000000008"
                    check(dest == pair[arm]["done"]["adapter"], "unexpected adapter path")
                yield f"{step}-{arm}-{seed}", dest, pair[arm]


def config_sha(folder):
    return hashlib.sha256(guest.fetch("htb", "cat", folder + "/export/adapter_config.json")).hexdigest()


def collect(lab, model, data):
    read_model(model)
    base = directory_identity(DIGESTS)
    rows = reserved(data)
    official = public_splits(data)[2]
    runs = {s: json.loads((lab / (file + ".json")).read_bytes()) for s, file in FILES.items()}
    all_exports = list(exports(runs))
    scores = {}
    for name, path, arm in all_exports:
        if "manifest" in arm:
            m = arm["manifest"]
            config = m["files"]["adapter_config.json"]["sha256"]
            value = guest.grade(path, model, rows, m["step"], m["run_fingerprint"], base)
            check(value.pop("manifest") == m, "export manifest changed")
        else:
            # The first TRL run bound the weights only. Regrade the official
            # questions and check the exact configuration around both reads.
            config = config_sha(path)
            check(config in CONFIGS, "TRL adapter configuration")
            again = online.grade_trl(path, model, official)
            check(
                again["evaluation"] == arm["evaluation"]
                and again["adapter_sha256"] == arm["adapter_sha256"],
                "official grades changed",
            )
            value = online.grade_trl(path, model, rows)
            check(config_sha(path) == config, "configuration changed while grading")
            value["official_recheck"] = again["evaluation"]
        value["config_sha256"] = config
        check(value["adapter_sha256"] == arm["adapter_sha256"], "export weights changed")
        scores[name] = value
        print(f"Verified {len(scores)}/{len(all_exports)} exports", flush=True)
    raw = dict(revision=banking.REVISION, sha256=SHA, sizes=list(SIZES), scores=scores)
    summarize(raw, runs)
    return raw


def metrics(grade, initial):
    from .report import check_scores

    check_scores(grade, sum(SIZES), "policy holdout")
    check(grade["checked_generations"] == sum(SIZES), "greedy check incomplete")
    flags = grade["outcomes"]
    counts = []
    start = 0
    for n in SIZES:
        counts.append(flags[start : start + n].count(2))
        start += n
    changes = [int(y == 2) - int(x == 2) for x, y in zip(initial, flags, strict=True)]
    return dict(
        exact=sum(counts),
        by_class=counts,
        balanced=fmean(c / n for c, n in zip(counts, SIZES, strict=True)),
        nll=grade["target_nll"],
        fixes=changes.count(1),
        losses=changes.count(-1),
    )


def direction(start, trials):
    wins = sum(r["balanced"] > start["balanced"] for r in trials)
    mean_score = fmean(r["balanced"] for r in trials)
    mean_loss = fmean(r["nll"] for r in trials)
    return dict(
        wins=wins,
        exact=sum(r["exact"] for r in trials),
        balanced=mean_score,
        nll=mean_loss,
        consistent=(wins >= 5 and mean_score > start["balanced"] and mean_loss < start["nll"]),
    )


def summarize(raw, runs):
    check(raw["revision"] == banking.REVISION and raw["sha256"] == SHA, "input identity")
    check(tuple(raw["sizes"]) == SIZES, "class distribution")
    scores = raw["scores"]
    expected = {name: arm for name, _, arm in exports(runs)}
    check(set(scores) == set(expected), "export identities")
    for name, arm in expected.items():
        record = scores[name]
        check(record["adapter_sha256"] == arm["adapter_sha256"], "export identities")
        check(record["config_sha256"] in CONFIGS, "adapter configuration")
        if "manifest" in arm:
            check(
                record["config_sha256"] == arm["manifest"]["files"]["adapter_config.json"]["sha256"],
                "native configuration",
            )
        else:
            check(record["official_recheck"] == arm["evaluation"], "official recheck")
    results = {}
    for step in FILES:
        parent = scores[f"{step}-parent"]["evaluation"]
        initial = parent["outcomes"]
        start = metrics(parent, initial)
        rows = []
        for seed in online.SEEDS:
            row = dict(seed=seed)
            for arm in online.ARMS:
                row[arm] = metrics(scores[f"{step}-{arm}-{seed}"]["evaluation"], initial)
            rows.append(row)
        results[step] = dict(
            start=start,
            rows=rows,
            summary={arm: direction(start, [r[arm] for r in rows]) for arm in online.ARMS},
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("lab", "model", "banking77", "report"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir():
        parser.error("choose a fresh output in an existing directory")
    write_new(args.report, collect(args.lab, args.model, args.banking77))


if __name__ == "__main__":
    main()

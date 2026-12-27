"""Time the complete CPU SFT-to-GRPO workflow, including both export evaluations."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median

from hematrain import __version__

from .compare import installed_version, write_new
from .pretrained import MODEL, REVISION, evaluate, public_splits, read_model, run

SEEDS = (42, 43, 44) * 2
ARMS = {"previous": ("ddp", "grpo"), "current": ("shared", "grpo_shared")}


def order_for(pair):
    return ["previous", "current"] if pair % 2 == 0 else ["current", "previous"]


def compact(stage):
    return {
        "launch_seconds": stage["launch_seconds"],
        "step": stage["training"]["step"],
        "samples": stage["training"]["samples"],
        "tokens": stage["training"]["tokens"],
        "completions": stage.get("completions", 0),
        "start": stage.get("initial_adapter_sha256"),
        "export": stage["adapter_sha256"],
        "exact": stage["evaluation"]["exact_with_eos"],
        "outcomes_sha256": hashlib.sha256(bytes(stage["evaluation"]["outcomes"])).hexdigest(),
        "nll": stage["evaluation"]["target_nll"],
    }


def matches(observed, expected, *, nll, batch_size):
    """Batched GEMMs may round differently. Grades and all other fields are exact."""
    if batch_size == 1:
        return observed == expected
    return (
        batch_size == 16
        and observed.keys() == expected.keys()
        and math.isclose(observed[nll], expected[nll], rel_tol=0, abs_tol=1e-5)
        and observed == (expected | {nll: observed[nll]})
    )


def validate_arm(row, key, reference, *, batch_size=1):
    duration = 0
    for name, stage in zip(("sft", "grpo"), ARMS[key], strict=True):
        observed = row[name]
        expected = compact(dict(reference[stage], launch_seconds=observed["launch_seconds"]))
        if (
            not matches(observed, expected, nll="nll", batch_size=batch_size)
            or not 0 < observed["launch_seconds"] < math.inf
        ):
            raise ValueError(f"unmatched workflow at seed {reference['seed']}, stage {stage}")
        duration += observed["launch_seconds"]
    if not duration < row["wall_seconds"] < math.inf:
        raise ValueError("invalid process timers")
    return duration


def validate(result, original):
    """Reject different work, grading outcomes or final model weights."""
    reference = {r["seed"]: r for r in original}
    if (
        result["snapshot"] != MODEL
        or result["revision"] != REVISION
        or result["versions"] != ["0.1.0rc1", "0.1.0rc2"]
        or result["splits"] != original[0]["dataset"]["sha256"]
    ):
        raise ValueError("unexpected workflow environment")
    ratios, training = [], []
    for i, (seed, pair) in enumerate(zip(SEEDS, result["pairs"], strict=True)):
        order = order_for(i)
        if pair["seed"] != seed or pair["order"] != order:
            raise ValueError("unbalanced workflow order")
        durations = {
            k: validate_arm(pair[k], k, reference[seed], batch_size=result.get("eval_batch_size", 1))
            for k in ARMS
        }
        ratios.append(pair["previous"]["wall_seconds"] / pair["current"]["wall_seconds"])
        training.append(durations["previous"] / durations["current"])
    return {
        "total_ratios": ratios,
        "launch_ratios": training,
        "total_median": median(ratios),
        "launch_median": median(training),
    }


def stage_inputs(root, files):
    """Complete both immutable splits before warming up the evaluator."""
    for name, contents in zip(("sft-data", "policy-data"), files[:2], strict=True):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "train.jsonl").write_text(contents)


def run_arm(data_root, job, key, seed, launcher, checkout, model, queries, eval_batch_size):
    job.mkdir()
    sft, grpo = ARMS[key]
    began = time.perf_counter()
    adapter, first = run(
        job,
        launcher,
        model,
        sft,
        seed,
        144,
        held_out=queries,
        previous=checkout,
        eval_batch_size=eval_batch_size,
        data_root=data_root,
    )
    _, second = run(
        job,
        launcher,
        model,
        grpo,
        seed,
        144,
        initial=adapter,
        held_out=queries,
        previous=checkout,
        eval_batch_size=eval_batch_size,
        data_root=data_root,
    )
    elapsed = time.perf_counter() - began
    return dict(wall_seconds=elapsed, sft=compact(first), grpo=compact(second))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True, help="trusted frozen RC1 source and launcher")
    p.add_argument("--banking77", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="fresh job directory")
    p.add_argument(
        "--eval-batch-size",
        type=int,
        choices=(1, 16),
        default=1,
        help="use the same evaluation batch size for both releases",
    )
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("choose a fresh report filename in an existing directory")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    root = args.out.resolve()
    model = args.model.resolve(strict=True)
    previous = args.previous.resolve(strict=True)
    read_model(model)
    version = installed_version(
        previous, dict(os.environ, HEMATRAIN_PYTHON=sys.executable, PYTHONPATH=str(previous))
    )
    splits = public_splits(args.banking77)
    files = ["".join(json.dumps(x) + "\n" for x in split) for split in splits]
    original = json.loads(Path("benchmarks/results/rc2/banking.json").read_text())
    result = dict(
        snapshot=MODEL,
        revision=REVISION,
        platform=platform.platform(),
        versions=[version, __version__],
        eval_batch_size=args.eval_batch_size,
        splits=[hashlib.sha256(content.encode()).hexdigest() for content in files],
        pairs=[],
    )
    root.mkdir(parents=True)
    stage_inputs(root, files)
    # Warm only the independent verifier. Every two-rank job starts fresh.
    if not matches(
        evaluate(model, held_out=splits[2], batch_size=args.eval_batch_size),
        original[0]["base"],
        nll="target_nll",
        batch_size=args.eval_batch_size,
    ):
        raise ValueError("unexpected base model grades")

    for i, seed in enumerate(SEEDS):
        order = order_for(i)
        reference = next(r for r in original if r["seed"] == seed)
        pair = {"seed": seed, "order": order}
        for key in order:
            checkout = previous if key == "previous" else None
            launcher = (checkout or Path.cwd()) / "bin/hematrain"
            job = root / f"{i + 1}-{key}"
            pair[key] = run_arm(
                root,
                job,
                key,
                seed,
                launcher,
                checkout,
                model,
                splits[2],
                args.eval_batch_size,
            )
            write_new(job / "observation.json", pair[key])
            validate_arm(pair[key], key, reference, batch_size=args.eval_batch_size)
            print(f"Finished pair {i + 1}, {key}, seed {seed}", flush=True)
        result["pairs"].append(pair)
    result["paired"] = validate(result, original)
    write_new(args.report, result)
    print(result["paired"])


if __name__ == "__main__":
    main()

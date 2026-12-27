"""Untimed RC1 GRPO replay. The old launcher emitted no sampled-action hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch


def replay(rank, root, previous, settings):
    # Spawn fresh interpreters. Nothing from this release may occupy the old
    # worker's package namespace. Use RC1's loader, model, sampler and loss.
    sys.path.insert(0, str(previous))
    import torch
    import torch.distributed as dist

    from hematrain import __version__, training
    from hematrain.config import Train
    from hematrain.network import bind_fabric

    if (
        __version__ != "0.1.0rc1"
        or Path(training.__file__).resolve() != previous / "hematrain/training.py"
    ):
        raise ValueError("expected an isolated RC1 worker")
    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    os.environ["HEMATRAIN_INDEXER"] = str(previous / "bin/hematrain")
    actual = training.make_rollout
    digest = hashlib.sha256()
    counts = []

    def observe(*args, **kwargs):
        r = actual(*args, **kwargs)
        # Independently encode the ordered action, mask and reward buffers
        # from the old sampler in the same format as RC2's benchmark event.
        for v in (r.input_ids[:, r.prompt_length :], r.completion_mask, r.rewards):
            digest.update(str(tuple(v.shape)).encode("ascii"))
            digest.update(v.numpy().tobytes(order="C"))
        counts.append(int(r.completion_mask.sum()))
        return r

    cfg = Train.parse(settings)
    plan = dict(attempt=0, global_batch=4, micro_batch=2, accumulate=1, replicas=1, replica_workers=2)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        with patch.object(training, "make_rollout", observe):
            training.train(cfg, plan, torch.device("cpu"))
        (root / f"rank-{rank}.json").write_text(json.dumps([digest.hexdigest(), counts]))
    finally:
        dist.destroy_process_group()


def verify(evidence, paired):
    if (
        evidence["previous_version"] != paired["environment"]["previous_version"]
        or evidence["initial_adapter_sha256"] != paired["environment"]["initial_adapter_sha256"]
        or evidence["dataset_sha256"] != paired["environment"]["dataset"]["sha256"]
    ):
        raise ValueError("different previous release or training inputs")
    hashes = evidence["rank_sha256"]
    if len(hashes) != 2 or any(len(x) != 64 for x in hashes):
        raise ValueError("incomplete rank digests")
    expected = hashlib.sha256(b"".join(bytes.fromhex(x) for x in hashes)).hexdigest()
    for new, old in zip(paired["runs"]["hematrain"], paired["runs"]["previous"], strict=True):
        if (
            expected != new["action_sha256"]
            or evidence["losses"] != old["warmup_losses"] + old["losses"]
            or evidence["tokens"] != [r[0] for r in old["rollout_trace"]]
        ):
            raise ValueError("different sampled actions or RC1 loss trace")
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", required=True, type=Path, help="trusted RC1 source and launcher")
    p.add_argument(
        "--job", required=True, type=Path, help="seed 42 grpo.json from benchmarks.pretrained"
    )
    p.add_argument("--paired", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("use a new report name in an existing directory")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from torch.multiprocessing import spawn

    from .compare import write_new
    from .pretrained import read_model

    settings = json.loads(args.job.read_text())["train"]
    read_model(Path(settings["model"]))
    paired = json.loads(args.paired.read_text())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        settings.update(output=str(root / "worker"), steps=8, checkpoint_every=8, async_checkpoint=False)
        spawn(replay, args=(root, args.previous.resolve(strict=True), settings), nprocs=2)
        ranks = [json.loads((root / f"rank-{i}.json").read_text()) for i in range(2)]
        losses = [
            json.loads(s)["loss"] for s in (root / "worker/metrics.jsonl").read_text().splitlines()
        ]
        result = dict(
            previous_version="0.1.0rc1",
            initial_adapter_sha256=hashlib.sha256(
                (Path(settings["adapter"]) / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            dataset_sha256=hashlib.sha256(
                (Path(settings["data"]) / "train.jsonl").read_bytes()
            ).hexdigest(),
            rank_sha256=[r[0] for r in ranks],
            losses=losses,
            tokens=[sum(t) for t in zip(ranks[0][1], ranks[1][1], strict=True)],
        )
        print("Replay matched", verify(result, paired))
        write_new(args.report, result)


if __name__ == "__main__":
    main()

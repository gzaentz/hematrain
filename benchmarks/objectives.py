"""Isolate the two SFT loss kernels from launchers, networking and data order.

Replay both heads on identical weights before every update. Also let each head
train its own trajectory on the same two per-rank microbatches. Compare those
losses to an independently collected, rejected DDP timing pair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from benchmarks import banking
from benchmarks.pretrained import MODEL, REVISION, public_splits, read_model, records


def gradients(model, batches, *, fused):
    import torch

    from hematrain.training import supervised_loss

    params = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    tokens = sum(int(batch["labels"][:, 1:].ne(-100).sum()) for batch in batches)
    if tokens != 8:
        raise ValueError("expected two target tokens per ticket")
    total = torch.zeros(())
    for batch in batches:
        if fused:
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
                fused_lm_head=True,
            )
            nll = -output.log_probs.sum()
        else:
            nll = supervised_loss(model, batch, "cpu")
        (nll / tokens).backward()
        total += nll.detach()
    return (total / tokens).item(), torch.cat([p.grad.detach().flatten() for p in params])


def step(model, optimizer, flat):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    for p, block in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = block.view_as(p).clone()
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()


def trace(cfg):
    import torch
    from trl.trainer.utils import add_fused_lm_head

    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.model import load

    native, tokenizer = load(cfg)
    trl, _ = load(cfg)
    for a, b in zip(native.parameters(), trl.parameters(), strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("different starting weights")
    optimizers = []
    for model in (native, trl):
        model.train()
        add_fused_lm_head(model.get_base_model(), outputs=("log_probs", "entropy", "is_top1"))
        optimizers.append(
            torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0
            )
        )
    rows = []
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        stream = BatchStream(
            dataset, tokenizer, mode="sft", max_length=96, batch_size=2, seed=42, prefetch=0
        )
        updates = len(dataset) // 4
        if updates == 0 or cfg.steps % updates:
            raise ValueError("objective replay requires whole epochs")
        for epoch in range(cfg.steps // updates):
            ranks = [stream.batches(epoch=epoch, rank=i, world_size=2, drop_last=True) for i in range(2)]
            for batches in zip(*ranks, strict=True):
                # No new model, batch, RNG draw or optimizer update between the two evaluations.
                value, grad = gradients(native, batches, fused=False)
                fixed, alternate = gradients(native, batches, fused=True)
                other, trl_grad = gradients(trl, batches, fused=True)
                rows.append(
                    {
                        "step": len(rows) + 1,
                        "hematrain": value,
                        "trl": other,
                        "trl_at_hematrain_weights": fixed,
                        "same_weight_abs_loss_difference": abs(value - fixed),
                        "same_weight_relative_gradient_l2": (
                            (grad - alternate).norm() / grad.norm()
                        ).item(),
                    }
                )
                step(native, optimizers[0], grad)
                step(trl, optimizers[1], trl_grad)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--diagnostic", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--banking77", type=Path, help="use the verified four-intent training split")
    args = parser.parse_args()
    if os.path.lexists(args.report):
        parser.error("use a new output path")
    read_model(args.model)
    d = json.loads(args.diagnostic.read_text())
    if bool(args.banking77) != ("dataset" in d) or "trl" not in d:
        parser.error("expected the corresponding standard TRL diagnostic for the chosen dataset")
    if d.get("accepted") is not False or d["work"] != {
        "warmup": 8,
        "steps": 40,
        "samples": 160,
        "global_batch": 4,
        "tokens": 320,
    }:
        parser.error("expected a rejected 8 + 40 step two-rank ticket comparison")
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    import torch

    from hematrain.config import Train

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="hematrain-heads-") as temp:
        path = Path(temp) / "train.jsonl"
        with path.open("w") as out:
            for row in public_splits(args.banking77)[0] if args.banking77 else records(0):
                print(json.dumps(row), file=out)
        if args.banking77 and d["dataset"] != {
            "name": "PolyAI/BANKING77",
            "revision": banking.REVISION,
            "rows": banking.SIZES[0],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }:
            parser.error("diagnostic training data do not match")
        cfg = Train(model=str(args.model), data=temp, output=temp, steps=48, lr=0.0005, max_length=96)
        rows = trace(cfg)
    first = 0 if "trl_warmup" in d else d["work"]["warmup"]
    traces = {k: d.get(k + "_warmup", []) + d[k] for k in ("hematrain", "trl")}
    summary = {
        "snapshot": MODEL,
        "revision": REVISION,
        "steps": len(rows),
        "device": "cpu",
        "seed": 42,
        "max_same_weight_abs_loss_difference": max(x["same_weight_abs_loss_difference"] for x in rows),
        "max_same_weight_relative_gradient_l2": max(x["same_weight_relative_gradient_l2"] for x in rows),
        "max_separate_trajectory_abs_loss_difference": max(abs(x["hematrain"] - x["trl"]) for x in rows),
        "max_abs_difference_against_distributed_trace": {
            kind: max(
                abs(row[kind] - measured)
                for row, measured in zip(rows[first:], traces[kind], strict=True)
            )
            for kind in ("hematrain", "trl")
        },
    }
    if args.banking77:
        summary["dataset"] = d["dataset"]
    print(json.dumps(summary, indent=2))
    with args.report.open("x") as out:
        out.write(json.dumps({**summary, "rows": rows}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Offline adapter round trip with a pinned 135M model and synthetic or public tickets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DIGESTS = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
}

# Eight supervised templates, four rollout prompts and six held-out cases per
# class. No label legend is present in the instruction.
TICKETS = {
    "A": (
        "My bill is wrong.|Where is my invoice?|I need a payment receipt.|You charged me twice.|"
        "Can I change the card on file?|Why did the price increase?|My credit card was declined.|"
        "The tax on this invoice is wrong.",
        "What is this fee on my bill?|How can I update payment details?|I paid twice for one item.|"
        "I need my receipt for taxes.",
        "Why are there two charges on my statement?|I want a PDF of last month's invoice.|"
        "I have a new debit card.|The checkout says payment failed.|Where can I see all my bills?|"
        "VAT is missing from the receipt.",
    ),
    "B": (
        "I forgot my password.|I cannot log in.|The sign in button is broken.|"
        "My account is locked.|My verification code never arrived.|I need a password reset.|"
        "Two factor login failed.|I lost my authenticator.",
        "How can I unlock my account?|Help me log in again.|My password no longer works.|"
        "My sign in code expired.",
        "The password reset link is invalid.|I lost access to my profile.|"
        "I have been locked out for hours.|The login page takes me back to the start.|"
        "My authentication app is on my old phone.|It says my credentials are incorrect.",
    ),
    "C": (
        "Where is my package?|Shipping is taking too long.|I need the tracking number.|"
        "When will my order arrive?|My parcel is missing.|The courier went to the wrong house.|"
        "Change my shipping address.|How long does delivery take?",
        "Is the order still in transit?|I cannot track my package.|I need faster shipping.|"
        "Can the driver leave it outside?",
        "Where did the driver leave my order?|My tracking link is broken.|"
        "It was due yesterday and has not arrived.|Can I redirect the parcel to my office?|"
        "The shipment is stuck at a warehouse.|Do you deliver on Sundays?",
    ),
    "D": (
        "I want to return the shoes.|How do I exchange this item?|I need a return label.|"
        "Can I send it back?|What is your refund policy?|This size is wrong and I want a swap.|"
        "The item is broken and I need a replacement.|When will I receive my refund?",
        "How many days do I have to return it?|I want to exchange sizes.|I need a refund.|"
        "Can I get a replacement for this faulty item?",
        "Where is the form for sending this back?|Can I swap this for a larger one?|"
        "I want my money back for the damaged item.|How do I print a return slip?|"
        "What is the exchange window?|The refund still has not reached me.",
    ),
}


def _record(split, code, text):
    # BatchStream adds exactly one BOS, which is <|im_start|> here.
    prompt = (
        "user\nReply only with the support queue ID (A, B, C or D).\n"
        f"{text}<|im_end|>\n<|im_start|>assistant\n"
    )
    return {"prompt": prompt, "answer" if split == 1 else "response": code}


def records(split):
    for code, texts in TICKETS.items():
        for case in texts[split].split("|"):
            for prefix in ["", "Can you help? "] if split == 0 else [""]:
                yield _record(split, code, prefix + case)


def public_splits(path):
    from . import banking

    return [[_record(i, code, text) for code, text in rows] for i, rows in enumerate(banking.load(path))]


def directory_identity(digests):
    """Rebuild the model identity from the checksums of files read by the worker."""
    return hashlib.sha256(
        b"".join(k.encode() + b"\0" + bytes.fromhex(v) for k, v in sorted(digests.items()))
    ).hexdigest()


def pinned_workload(cfg, runtime, source, *, release, batch, adapter=None):
    """Predict the launcher's workload key without trusting a worker's ready message."""
    shard = b"train.jsonl"
    data = hashlib.sha256(
        b"hematrain-jsonl-v1\0" + len(shard).to_bytes(8, "big") + shard + bytes.fromhex(source)
    ).hexdigest()
    spec = dict(
        runtime=release,
        config=cfg.identity(),
        data=data,
        base=directory_identity(DIGESTS),
        adapter=adapter,
        dependencies=runtime["dependencies"],
        torch_build=runtime["torch"],
        global_batch=batch,
    )
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_model(path):
    for name, expected in DIGESTS.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"expected {name} from {MODEL} at {REVISION}")


def evaluate(snapshot, adapter=None, *, held_out=None, batch_size=1, double_weights=False):
    """Use stock Transformers and PEFT independently of the training loader."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    # Preserve the same input weights, then increase evaluation precision for
    # every example in an experiment that requests it, including generation.
    if double_weights:
        model.double()
    model.eval()
    return grade(
        model,
        tokenizer,
        records(2) if held_out is None else held_out,
        check_generation=held_out is not None,
        batch_size=batch_size,
    )


def grade(model, tokenizer, rows, *, check_generation, batch_size):
    """Score the last two predictions and independently decode without the answer."""
    import torch

    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("choose an evaluation batch size between 1 and 64")
    encoded = []
    for record in rows:
        prompt = [tokenizer.bos_token_id, *tokenizer.encode(record["prompt"], add_special_tokens=False)]
        target = tokenizer.encode(record["response"], add_special_tokens=False)
        if len(target) != 1 or len(prompt) + 2 > 96:
            raise ValueError("unexpected tokenization")
        encoded.append((prompt, target[0]))
    if not encoded:
        raise ValueError("expected evaluation rows")

    # Reduce left padding without changing the order of the reported grades.
    order = list(range(len(encoded)))
    if batch_size > 1:
        order.sort(key=lambda i: len(encoded[i][0]))
    outcomes = [0] * len(encoded)
    nll = [0.0] * len(encoded)
    eos = tokenizer.eos_token_id
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            width = max(len(encoded[i][0]) for i in indices)
            ids = torch.full((len(indices), width + 1), eos, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, i in enumerate(indices):
                prompt, target = encoded[i]
                offset = width - len(prompt)
                ids[j, offset:] = torch.tensor([*prompt, target])
                mask[j, offset:] = 1
            # The scalar oracle retains the original full vocabulary head.
            options = {}
            if batch_size > 1:
                # Keep the two teacher-forced states contiguous before the
                # CPU vocabulary projection. No trainer code is involved.
                keep = torch.tensor([-2, -1]) if sys.platform == "linux" else 2
                options = dict(logits_to_keep=keep, position_ids=(mask.cumsum(-1) - 1).clamp_min_(0))
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False, **options).logits[:, -2:]
            labels = torch.stack((ids[:, -1], torch.full_like(ids[:, -1], eos)), dim=-1)
            flags = logits.argmax(-1).eq(labels)
            if check_generation:
                decoded = model.generate(
                    input_ids=ids[:, :-1].contiguous(),
                    attention_mask=mask[:, :-1].contiguous(),
                    max_new_tokens=2,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=eos,
                )[:, width:].tolist()
            for j, i in enumerate(indices):
                nll[i] = torch.nn.functional.cross_entropy(
                    logits[j].float(), labels[j], reduction="sum"
                ).item()
                outcomes[i] = int(flags[j, 0]) + int(flags[j].all())
                if check_generation:
                    answer = labels[j].tolist()
                    greedy = int(decoded[j][:1] == answer[:1]) + int(decoded[j] == answer)
                    if greedy != outcomes[i]:
                        raise ValueError(f"stock greedy decode disagreed on case {i + 1}")
    result = {
        "tickets": len(outcomes),
        "correct_code": sum(x > 0 for x in outcomes),
        "exact_with_eos": outcomes.count(2),
        "target_nll": sum(nll) / (2 * len(outcomes)),
        "outcomes": outcomes,
    }
    if check_generation:
        result["checked_generations"] = len(outcomes)
    return result


def run(
    root,
    launcher,
    snapshot,
    name,
    seed,
    steps,
    initial=None,
    *,
    sft_window=4,
    outer_lr=0.7,
    held_out=None,
    port=29761,
    previous=None,
    eval_batch_size=1,
    data_root=None,
):
    rl = initial is not None
    cluster = {
        "nodes": [{"host": "local", "address": "127.0.0.1"}],
        "workers": 2,
        "target_nodes": 1,
        "min_nodes": 1,
        "global_batch": 4,
        "micro_batch": 2,
        "retries": 1,
        "port": port,
    }
    config = dict(
        mode="grpo" if rl else "sft",
        strategy="diloco" if name in {"diloco", "grpo_diloco", "diloco_lower"} else "ddp",
        seed=seed,
        model=str(snapshot),
        data=str((data_root or root) / ("policy-data" if rl else "sft-data")),
        output=str(root / name),
        steps=8 if rl else steps,
        max_length=96,
        lr=0.00005 if rl else 0.0005,
        lora_rank=8,
        lora_alpha=16,
        targets=["q_proj", "v_proj"],
        async_checkpoint=True,
        checkpoint_every=4 if rl else 16,
    )
    if config["strategy"] == "diloco":
        cluster.update(replica_workers=1)
        config.update(local_steps=2 if rl else sft_window, outer_lr=outer_lr, outer_momentum=0.9)
    codec = name.removeprefix("grpo_")
    if codec in {"fp16", "int8", "int12"}:
        config.update(gradient_compression=codec)
    if name in {"shared", "grpo_shared"}:
        config.update(prefix_sharing=True)
    if rl:
        config.update(
            adapter=str(initial),
            generations=4,
            temperature=1.25,
            policy_updates=2,
            max_new_tokens=4,
            beta=0.02,
        )
    job = root / (name + ".json")
    job.write_text(json.dumps({"cluster": cluster, "train": config}, indent=2) + "\n")
    log = root / (name + ".jsonl")
    env = dict(os.environ, HEMATRAIN_PYTHON=sys.executable)
    if previous is not None:
        env["PYTHONPATH"] = str(previous)
    with log.open("x") as stream:
        began = time.perf_counter()
        subprocess.run(
            [launcher, "run", job],
            env=env,
            cwd=previous,
            stdout=stream,
            check=True,
            timeout=1800,
        )
        launched_seconds = time.perf_counter() - began
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"event"')]
    ready = [row for row in events if row["event"] == "ready"]
    updates = [row for row in events if row["event"] == "step"]
    last = events[-1]
    if (
        len(ready) != 1
        or ready[0]["world"] != 2
        or ready[0]["mode"] != config["mode"]
        or ready[0]["strategy"] != config["strategy"]
        or ready[0]["step"] != 0
        or ready[0]["indexer"] != "blood"
        or ready[0]["gradient_compression"] != config.get("gradient_compression", "none")
        or ready[0].get("prefix_sharing", False) != config.get("prefix_sharing", False)
        or len(updates) * config.get("local_steps", 1) != config["steps"]
        or last["event"] != "done"
        or last["step"] != config["steps"]
        or last["samples"] != config["steps"] * cluster["global_batch"]
    ):
        raise RuntimeError(f"incomplete run, inspect {log}")
    export = Path(last.pop("adapter"))
    summary = {
        "launch_seconds": launched_seconds,
        "trainable": ready[0]["trainable"],
        "total": ready[0]["total"],
        "training": {k: v for k, v in last.items() if k != "event"},
        "evaluation": evaluate(snapshot, export, held_out=held_out, batch_size=eval_batch_size),
        "nonzero_gradient_reports": sum(e["grad_norm"] > 0 for e in updates),
    }
    if held_out is not None:
        summary["settings"] = {
            k: v for k, v in config.items() if k not in {"model", "data", "output", "adapter"}
        }
        summary["global_batch"] = cluster["global_batch"]
        summary["micro_batch"] = cluster["micro_batch"]
        if rl:
            with (initial / "adapter_model.safetensors").open("rb") as stream:
                summary["initial_adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (export / "adapter_model.safetensors").open("rb") as stream:
            summary["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if rl:
        width = config.get("local_steps", 1)
        if any(
            u["sequence_count"] != cluster["global_batch"] * width * config["generations"]
            for u in updates
        ):
            raise RuntimeError("rollout count changed")
        if held_out is not None:
            summary["completions"] = int(sum(u["sequence_count"] for u in updates))
        summary["nonconstant_reward_groups"] = sum(
            round((1 - row["zero_std_group_fraction"]) * cluster["global_batch"] * width)
            for row in updates
        )
        summary["rollout_seconds"] = sum(row["rollout_seconds"] for row in updates)
        summary["reward_mean"] = sum(row["reward_mean"] for row in updates) / len(updates)
    return export, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--banking77",
        type=Path,
        help="use four BANKING77 intents from this directory and include FP16 and a lower outer rate",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="fresh directory for logs, data and adapters"
    )
    parser.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    parser.add_argument("--eval-batch-size", type=int, default=1, help="grade 1 to 64 queries together")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=29761, help="first TCP rendezvous port")
    parser.add_argument(
        "--steps", type=int, choices=(48, 144), help="SFT horizon. Default 48, or 144 on BANKING77"
    )
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--codec",
        choices=("int8", "int12", "fp16"),
        help="run a compressed SFT and GRPO pair from its own SFT export",
    )
    study.add_argument(
        "--performance",
        action="store_true",
        help="compare ordinary DDP, shared prefixes and int8 across SFT and GRPO",
    )
    study.add_argument(
        "--fp16", action="store_true", help="run just DDP SFT with FP16 gradient compression"
    )
    study.add_argument(
        "--sft-window",
        type=int,
        choices=(2, 4, 8, 16),
        help="run just DiLoCo SFT with this synchronization interval, for sensitivity tests",
    )
    parser.add_argument(
        "--outer-lr", type=float, help="override the outer learning rate for --sft-window"
    )
    args = parser.parse_args()
    if not 1 <= args.eval_batch_size <= 64:
        parser.error("eval-batch-size must be between 1 and 64")
    if args.steps is None:
        args.steps = 144 if args.banking77 is not None else 48
    if args.outer_lr is not None and (
        not args.sft_window or not math.isfinite(args.outer_lr) or args.outer_lr <= 0
    ):
        parser.error("--outer-lr requires --sft-window and a positive finite rate")
    os.environ.update(
        HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    read_model(args.model)
    if args.banking77 is None:
        splits = [list(records(i)) for i in range(3)]
    else:
        from . import banking

        splits = public_splits(args.banking77)
    root = args.out
    root.mkdir(mode=0o700, parents=True)
    for split, path in enumerate(("sft-data", "policy-data", "held-out")):
        folder = root / path
        folder.mkdir()
        with (folder / "train.jsonl").open("x") as stream:
            for record in splits[split]:
                print(json.dumps(record), file=stream)
    held_out = splits[2] if args.banking77 is not None else None
    result = {
        "snapshot": MODEL,
        "revision": REVISION,
        "device": "two CPU ranks on one host",
        "seed": args.seed,
        "base": evaluate(args.model, held_out=held_out, batch_size=args.eval_batch_size),
        "eval_batch_size": args.eval_batch_size,
    }
    if args.banking77 is not None:
        result["dataset"] = {
            "name": "PolyAI/BANKING77",
            "revision": banking.REVISION,
            "classes": list(banking.CLASSES),
            "split_sizes": [len(split) for split in splits],
            "sha256": [
                hashlib.sha256((root / folder / "train.jsonl").read_bytes()).hexdigest()
                for folder in ("sft-data", "policy-data", "held-out")
            ],
        }
    print("base", result["base"], flush=True)
    sft = {}
    if args.sft_window:
        result["sft_window"] = args.sft_window
        result["outer_lr"] = args.outer_lr or 0.7
    stages = ("diloco",) if args.sft_window else ("ddp", "diloco", "grpo", "grpo_diloco")
    if args.codec:
        stages = (args.codec, f"grpo_{args.codec}")
    elif args.performance:
        stages = ("ddp", "grpo", "shared", "grpo_shared", "int8", "grpo_int8")
    elif args.fp16:
        stages = ("fp16",)
    elif args.banking77 is not None and not args.sft_window:
        stages += ("fp16", "diloco_lower")
    for stage in stages:
        warm_start = None
        if stage.startswith("grpo"):
            # The DiLoCo comparison uses the same DDP export on both arms.
            parent = "ddp" if stage in ("grpo", "grpo_diloco") else stage.removeprefix("grpo_")
            warm_start = sft[parent]
        export, result[stage] = run(
            root,
            args.launcher,
            args.model,
            stage,
            args.seed,
            args.steps,
            warm_start,
            port=args.port,
            sft_window=args.sft_window or 4,
            outer_lr=0.2 if stage == "diloco_lower" else args.outer_lr or 0.7,
            held_out=held_out,
            eval_batch_size=args.eval_batch_size,
        )
        if not stage.startswith("grpo"):
            sft[stage] = export
        print(stage, result[stage], flush=True)
        (root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

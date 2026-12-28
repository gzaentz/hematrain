"""Matched whole-run DDP, compressed gradients and DiLoCo traffic for the SSH lab.

The interface counters include all eth0 traffic, including SSH, Gloo and
control traffic. Checkpoints use the lab's local shared volume. These figures
are not isolated collective byte counts or a WAN performance prediction.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import time
import uuid

from benchmarks.pretrained import MODEL, REVISION

_STEPS = 48
_WINDOW = 4
_CHECKPOINT = 16
_CODECS = ("fp16", "int8", "int12")

_TICKETS = r"""
import json
import sys
from pathlib import Path
from pretrained_probe import evaluate

metrics = evaluate(Path(json.loads(sys.argv[1])["model"]), Path(sys.argv[2]))
print(json.dumps({
    "loss": metrics["target_nll"], "tokens": 2 * metrics["tickets"],
    "examples": metrics["tickets"], "exact_with_eos": metrics["exact_with_eos"]
}))
"""

# Executed inside a training container after the measured interval. Evaluate
# completion tokens and EOS on prompts absent from the lab's copy dataset.
_EVALUATE = r"""
import json
import sys
import torch
import torch.nn.functional as F
from hematrain.config import Train
from hematrain.model import load

torch.set_num_threads(1)
cfg = Train.parse(dict(json.loads(sys.argv[1]), adapter=sys.argv[2]))
model, tok = load(cfg)
model.eval()
loss_sum = 0.0
count = 0
with torch.no_grad():
    for number in [10, 21, 32, 43, 54, 65, 76, 87]:
        prompt = tok.encode(f"Copy {number} -> ", add_special_tokens=False)
        if tok.bos_token_id is not None:
            prompt = [tok.bos_token_id] + prompt
        answer = tok.encode(str(number), add_special_tokens=False) + [tok.eos_token_id]
        ids = torch.tensor([prompt + answer], dtype=torch.long)
        labels = torch.tensor([[-100] * len(prompt) + answer], dtype=torch.long)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        loss_sum += F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum",
        ).item()
        count += int(labels[:, 1:].ne(-100).sum())
print(json.dumps({"loss": loss_sum / count, "tokens": count, "examples": 8}))
"""


def _counters(peers, execute):
    stats = "/sys/class/net/eth0/statistics"
    values = []
    for peer in peers:
        raw = execute(peer, "cat", f"{stats}/tx_bytes", f"{stats}/rx_bytes")
        try:
            tx, rx = map(int, raw.split())
        except (AttributeError, ValueError, TypeError) as exc:
            raise RuntimeError("invalid interface counters") from exc
        if min(tx, rx) < 0:
            raise RuntimeError("negative interface counter")
        values.append(dict(tx=tx, rx=rx))
    return values


def valid_traffic(peers):
    """Allow bounded control traffic and sampling skew between the two interfaces."""
    if len(peers) != 2 or any(
        type(p.get(k)) is not int or p[k] <= 0 for p in peers for k in ("tx", "rx")
    ):
        return False
    return all(
        math.isclose(peers[i]["tx"], peers[1 - i]["rx"], rel_tol=0.01, abs_tol=65536) for i in (0, 1)
    )


def traffic(before, after):
    deltas = []
    for first, last in zip(before, after, strict=True):
        delta = {key: last[key] - first[key] for key in ("tx", "rx")}
        if min(delta.values()) < 0:
            raise RuntimeError("interface counter reset during benchmark")
        deltas.append(delta)
    if not valid_traffic(deltas):
        raise RuntimeError("inconsistent two-peer interface counters")
    return deltas


def _spec(job, peers, strategy, run_id, *, pretrained=False):
    spec = copy.deepcopy(job)
    cluster = spec["cluster"]
    cluster.update(
        nodes=[{"host": peer, "address": peer} for peer in peers],
        workers=1,
        target_nodes=2,
        min_nodes=2,
        global_batch=4,
        micro_batch=1,
        retries=0,
    )
    cluster.pop("replica_workers", None)
    train = spec["train"]
    for key in ("local_steps", "outer_lr", "outer_momentum", "gradient_compression"):
        train.pop(key, None)
    train.update(
        output=f"/shared/compare-{run_id}-{strategy}",
        data="/lab/examples/compare",
        shards=["train.jsonl"],
        steps=_STEPS,
        checkpoint_every=_CHECKPOINT,
        mode="sft",
        device="cpu",
        dtype="float32",
        strategy="ddp" if strategy in _CODECS else strategy,
        seed=42,
        lr=0.002,
        lora_rank=32,
        lora_alpha=64,
        targets=["q_proj", "v_proj", "lm_head"],
    )
    if pretrained:
        cluster.update(micro_batch=2)
        train.update(
            model="/shared/snapshot",
            data="/shared/tickets",
            max_length=96,
            lora_rank=8,
            lora_alpha=16,
            targets=["q_proj", "v_proj"],
            lr=0.0005,
        )
    if strategy == "diloco":
        train.update(local_steps=_WINDOW, outer_lr=0.7, outer_momentum=0.9)
    if strategy in _CODECS:
        train.update(gradient_compression=strategy)
    return spec


def _number(value, name, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise RuntimeError(f"invalid benchmark {name}")
    return value


def costs(events):
    """Separate time inside synchronous snapshot, transfer, publication and barrier."""
    commits = [e for e in events if e.get("event") == "step" and e["committed"]]
    if [e["step"] for e in commits] != list(range(_CHECKPOINT, _STEPS + 1, _CHECKPOINT)):
        raise RuntimeError("expected three checkpoint events")
    waits = [_number(e.get("checkpoint_seconds"), "checkpoint seconds", positive=True) for e in commits]
    peak = _number(events[-1].get("peak_rss_bytes"), "worker RSS", positive=True)
    if sum(waits) > events[-1]["seconds"]:
        raise RuntimeError("more checkpoint time than training time")
    return {
        "checkpoint_seconds": sum(waits),
        "checkpoint_times": waits,
        "peak_rss_bytes": peak,
    }


def _verify(events, strategy, *, pretrained=False):
    if isinstance(events, dict):
        events = events.get("events")
    if not isinstance(events, list):
        raise RuntimeError("launch must return benchmark events")
    ready = [e for e in events if e.get("event") == "ready"]
    done = [e for e in events if e.get("event") == "done"]
    steps = [e for e in events if e.get("event") == "step"]
    width = _WINDOW if strategy == "diloco" else 1
    if (
        len(ready) != 1
        or len(done) != 1
        or not events
        or events[-1] != done[0]
        or ready[0].get("world") != 2
        or ready[0].get("attempt") != 0
        or ready[0].get("step") != 0
        or ready[0].get("strategy") != ("ddp" if strategy in _CODECS else strategy)
        or ready[0].get("gradient_compression", "none") != (strategy if strategy in _CODECS else "none")
        or ready[0].get("global_batch") != 4
        or ready[0].get("replicas") != (2 if strategy == "diloco" else 1)
        or done[0].get("step") != _STEPS
        or done[0].get("resumed_from") != 0
        or done[0].get("samples") != _STEPS * 4
        or [e.get("step") for e in steps] != list(range(width, _STEPS + 1, width))
    ):
        raise RuntimeError("unexpected benchmark placement, steps, or resume")
    trainable = _number(ready[0].get("trainable"), "trainable", positive=True)
    if type(trainable) is not int:
        raise RuntimeError("invalid trainable parameter count")
    payload = trainable * (2 if strategy == "fp16" else 4)
    if strategy in ("int8", "int12"):
        payload = ready[0].get("packed_gradient_bytes")
        bits = 8 if strategy == "int8" else 12
        minimum = (bits * trainable + 7) // 8 + 4 * ((trainable + 255) // 256)
        # The pinned q/v matrices all contain whole 256-element scale blocks.
        # Other shapes can add padding at parameter boundaries.
        if (
            type(payload) is not int
            or not minimum <= payload <= 6 * trainable
            or (payload - minimum) % 4
            or (pretrained and payload != minimum)
        ):
            raise RuntimeError("invalid compressed gradient payload")
    token_windows = []
    window_tokens = 0
    for e in steps:
        if (
            e.get("world") != 2
            or e.get("attempt") != 0
            or e.get("committed") != (e["step"] % _CHECKPOINT == 0)
        ):
            raise RuntimeError("benchmark placement or checkpoint cadence changed")
        tokens = _number(e.get("tokens"), "step tokens", positive=True)
        if type(tokens) is not int:
            raise RuntimeError("invalid benchmark token count")
        _number(e.get("loss"), "step loss")
        if strategy == "diloco":
            if (
                e.get("local_steps") != _WINDOW
                or e.get("replicas") != 2
                or e.get("delta_bytes_per_leader") != trainable * 4
            ):
                raise RuntimeError("unexpected DiLoCo synchronization or FP32 payload")
            token_windows.append(tokens)
        else:
            window_tokens += tokens
            if e["step"] % _WINDOW == 0:
                token_windows.append(window_tokens)
                window_tokens = 0
    total_tokens = sum(token_windows)
    if done[0].get("tokens") != total_tokens:
        raise RuntimeError("benchmark token totals do not agree")
    seconds = _number(done[0].get("seconds"), "training seconds", positive=True)
    _number(done[0].get("final_loss"), "final loss")
    adapter = done[0].get("adapter")
    if not isinstance(adapter, str) or not adapter.startswith("/shared/compare-"):
        raise RuntimeError("unexpected benchmark adapter location")
    return {
        "done": done[0],
        "trainable": trainable,
        "token_windows": token_windows,
        "training_seconds": seconds,
        "syncs": len(steps),
        # Gradient or delta tensor volume per rank/leader, excluding
        # metrics, protocol overhead, and the collective algorithm's traffic.
        "logical_tensor_bytes_per_participant": payload * len(steps),
    }


def compare(job, peers, execute, launch, repeats=3, *, pretrained=False, candidate="diloco"):
    """Run matched trials on exactly two dedicated lab peers.

    execute(peer, *argv) returns stdout; launch("run", spec) returns events.
    No containers are started or removed here. Results omit peer names and
    output paths. Training and whole-run wall times are reported separately.
    """
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("repeats must be an integer between 1 and 20")
    if len(peers) != 2 or len(set(peers)) != 2:
        raise ValueError("compare requires two distinct training peers")
    if candidate not in ("diloco", *_CODECS):
        raise ValueError("unsupported comparison")
    rows = []
    for trial in range(repeats):
        order = ("ddp", candidate) if trial % 2 == 0 else (candidate, "ddp")
        pair = {}
        for strategy in order:
            spec = _spec(job, peers, strategy, f"{uuid.uuid4().hex}-{trial}", pretrained=pretrained)
            before = _counters(peers, execute)
            start = time.perf_counter()
            events = launch("run", spec)
            elapsed = time.perf_counter() - start
            after = _counters(peers, execute)
            verified = _verify(events, strategy, pretrained=pretrained)
            peer_bytes = traffic(before, after)
            raw = execute(
                peers[0],
                "python3",
                "-c",
                _TICKETS if pretrained else _EVALUATE,
                json.dumps(spec["train"]),
                verified["done"]["adapter"],
            )
            try:
                evaluation = json.loads(raw.splitlines()[-1])
            except (ValueError, IndexError, AttributeError) as exc:
                raise RuntimeError("invalid benchmark evaluation output") from exc
            loss = _number(evaluation.get("loss"), "evaluation loss")
            eval_tokens = _number(evaluation.get("tokens"), "evaluation tokens", positive=True)
            if (evaluation.get("examples"), eval_tokens) != ((24, 48) if pretrained else (8, 24)):
                raise RuntimeError("evaluation sample changed")
            row = {
                "trial": trial + 1,
                "strategy": strategy,
                **costs(events["events"] if isinstance(events, dict) else events),
                "elapsed_seconds": elapsed,
                "training_seconds": verified["training_seconds"],
                "tokens": verified["done"]["tokens"],
                "samples": verified["done"]["samples"],
                "tokens_per_second": verified["done"]["tokens"] / verified["training_seconds"],
                "final_training_loss": verified["done"]["final_loss"],
                "evaluation_loss": loss,
                "evaluation_tokens": eval_tokens,
                "trainable_parameters": verified["trainable"],
                "synchronizations": verified["syncs"],
                "logical_tensor_bytes_per_participant": verified["logical_tensor_bytes_per_participant"],
                "peer_interface_bytes": peer_bytes,
                "tx_bytes": sum(p["tx"] for p in peer_bytes),
                "rx_bytes": sum(p["rx"] for p in peer_bytes),
            }
            if pretrained:
                exact = evaluation.get("exact_with_eos")
                if type(exact) is not int or not 0 <= exact <= 24:
                    raise RuntimeError("invalid held-out ticket score")
                if row["tokens"] != 384 or row["trainable_parameters"] != 460800:
                    raise RuntimeError("pretrained workload changed")
                row["exact_with_eos"] = exact
            rows.append(row)
            pair[strategy] = (row, verified["token_windows"])
        ddp, dw = pair["ddp"]
        alternative, lw = pair[candidate]
        if dw != lw or any(
            ddp[k] != alternative[k]
            for k in ("tokens", "samples", "trainable_parameters", "evaluation_tokens")
        ):
            raise RuntimeError("compared jobs did not process the same workload")
        print("Validated traffic pair", json.dumps(rows[-2:], allow_nan=False), flush=True)
    metrics = (
        "elapsed_seconds",
        "training_seconds",
        "checkpoint_seconds",
        "peak_rss_bytes",
        "tokens_per_second",
        "final_training_loss",
        "evaluation_loss",
        "tx_bytes",
        "rx_bytes",
        "logical_tensor_bytes_per_participant",
    )
    medians = {
        strategy: {
            metric: statistics.median(r[metric] for r in rows if r["strategy"] == strategy)
            for metric in metrics
        }
        for strategy in ("ddp", candidate)
    }
    setup = _spec(job, peers, candidate, "settings", pretrained=pretrained)
    train = setup["train"]
    task = (
        "24 synthetic held-out support tickets"
        if pretrained
        else "eight synthetic held-out copy prompts"
    )
    return {
        "settings": {
            "trials": repeats,
            "workers_per_host": 1,
            "hosts": 2,
            "model": MODEL if pretrained else "tiny",
            "revision": REVISION if pretrained else None,
            "dataset": "benchmarks.pretrained.records(0)"
            if pretrained
            else "examples/compare/train.jsonl",
            "held_out": "benchmarks.pretrained.records(2)"
            if pretrained
            else [10, 21, 32, 43, 54, 65, 76, 87],
            "global_batch": 4,
            "micro_batch": setup["cluster"]["micro_batch"],
            "steps": _STEPS,
            "checkpoint_every": _CHECKPOINT,
            **{
                key: train[key]
                for key in (
                    "lora_rank",
                    "lora_alpha",
                    "local_steps",
                    "outer_lr",
                    "outer_momentum",
                    "lr",
                    "seed",
                    "targets",
                    "gradient_compression",
                )
                if key in train
            },
        },
        "measurement": (
            "Whole-run eth0 counters include SSH, Gloo and other interface traffic. "
            "The shared checkpoint volume is local. Logical tensor bytes exclude "
            "metrics and protocol overhead and are not wire bytes. Evaluation uses "
            f"{task} outside the timed run."
        ),
        "median": medians,
        "runs": rows,
    }


def public_inputs(splits, write):
    import hashlib

    from . import banking

    hashes = []
    for path, rows, count in zip(("tickets", "rollouts"), splits[:2], banking.SIZES[:2], strict=True):
        if len(rows) != count:
            raise ValueError("unexpected public training split")
        text = "".join(json.dumps(r) + "\n" for r in rows)
        hashes.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
        write(f"/shared/{path}/train.jsonl", text)
    return dict(
        snapshot=MODEL,
        revision=REVISION,
        dataset="PolyAI/BANKING77",
        dataset_revision=banking.REVISION,
        sha256=hashes,
    )


def policy_config(train, adapter, output):
    train.update(
        mode="grpo",
        adapter=adapter,
        data="/shared/rollouts",
        output=output,
        lr=0.00005,
        temperature=1.25,
        policy_updates=2,
        beta=0.02,
        generations=4,
        max_new_tokens=4,
    )


def prefix_study(job, peers, launch, repeats, splits, write):
    """Isolate prefix sharing with two real SSH peers and the public fixture."""
    from .fleet import race

    def log_pair(row):
        print("Validated pair", json.dumps(row, allow_nan=False), flush=True)

    if len(set(peers)) != 2 or repeats < 2 or repeats % 2:
        raise ValueError("expected two training peers and balanced pairs")
    settings = _spec(job, peers, "ddp", "initial", pretrained=True)
    train = settings["train"]
    train.update(steps=144, checkpoint_every=16)
    results = public_inputs(splits, write)
    results.update(initial_sft_steps=144, initial_sft_seed=train["seed"])
    results["sft"] = race(settings, "prefix_sharing", 8, 40, repeats, launch, on_pair=log_pair)
    # Warm-start both GRPO arms from one fixed adapter trained in the same lab.
    events = launch("run", settings)
    saved = events[-1]
    if (
        saved["event"] != "done"
        or saved["step"] != 144
        or saved["resumed_from"] != 0
        or saved["tokens"] != 1152
        or saved["samples"] != 576
    ):
        raise RuntimeError("invalid GRPO starting adapter")
    policy_config(train, saved["adapter"], "/shared/compare-policy")
    results["grpo"] = race(settings, "prefix_sharing", 2, 6, repeats, launch, on_pair=log_pair)
    return results


# Grade after the network counters close. Only this fresh evaluator receives
# the held-out rows. It does not use the trainer's tokenizer or scoring code.
_GRADE = r"""
import hashlib, json, sys
from pathlib import Path
from pretrained_probe import evaluate

def digest(adapter):
    return hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()

rows = sys.stdin.buffer.read()
export, initial = sys.argv[1:]
training = Path("/shared/rollouts" if initial else "/shared/tickets") / "train.jsonl"
grade = evaluate(Path("/shared/snapshot"), Path(export),
                 held_out=[json.loads(s) for s in rows.splitlines()], batch_size=16)
print(json.dumps(dict(evaluation=grade, test_sha256=hashlib.sha256(rows).hexdigest(),
                      input_sha256=hashlib.sha256(training.read_bytes()).hexdigest(),
                      adapter_sha256=digest(export),
                      manifest=json.loads((Path(export) / "hematrain.json").read_bytes()),
                      initial_adapter_sha256=digest(initial) if initial else None), allow_nan=False))
"""


def _measured_stage(spec, peers, launch, execute, held_out):
    """One complete training launch and independent evaluation, on separate clocks."""
    from .compare import worker_signature

    cfg = spec["train"]
    before = _counters(peers, execute)
    start = time.perf_counter()
    events = launch("run", spec)
    elapsed = time.perf_counter() - start
    deltas = traffic(before, _counters(peers, execute))
    (ready,) = (e for e in events if e["event"] == "ready")
    done = events[-1]
    updates = [e for e in events if e["event"] == "step"]
    steps = cfg["steps"]
    if not (
        ready["step"] == ready["attempt"] == 0
        and ready["indexer"] == "blood"
        and ready["mode"] == cfg["mode"]
        and ready["gradient_compression"] == cfg.get("gradient_compression", "none")
        and ready["world"] == 2
        and ready["strategy"] == "ddp"
        and ready["prefix_sharing"] == cfg.get("prefix_sharing", False)
        and done["event"] == "done"
        and done["step"] == steps
        and done["resumed_from"] == 0
        and done["samples"] == steps * 4
        and done["tokens"] == sum(e["tokens"] for e in updates)
        and [e["step"] for e in updates] == list(range(1, steps + 1))
        and all(e["attempt"] == 0 and e["world"] == 2 for e in updates)
        and [e["step"] for e in updates if e["committed"]]
        == list(range(cfg["checkpoint_every"], steps + 1, cfg["checkpoint_every"]))
    ):
        raise RuntimeError("unexpected public precision benchmark trajectory")
    start = time.perf_counter()
    response = execute(
        peers[0],
        "python3",
        "-c",
        _GRADE,
        done["adapter"],
        cfg.get("adapter", ""),
        stdin=held_out,
        timeout=900,
    )
    evaluation_seconds = time.perf_counter() - start
    result = dict(
        worker=worker_signature(ready, cfg, done["peak_cuda_bytes"]),
        settings={k: v for k, v in cfg.items() if k not in ("output", "adapter")},
        launch_seconds=elapsed,
        training_seconds=done["seconds"],
        evaluation_seconds=evaluation_seconds,
        peer_interface_bytes=deltas,
        peak_rss_bytes=done["peak_rss_bytes"],
        samples=done["samples"],
        tokens=done["tokens"],
        completions=sum(e.get("sequence_count", 0) for e in updates),
        nonzero_gradients=sum(e["grad_norm"] > 0 for e in updates),
        mixed_groups=sum(round(4 * (1 - e.get("zero_std_group_fraction", 1))) for e in updates),
        checkpoints=[e["step"] for e in updates if e["committed"]],
        losses=[e["loss"] for e in updates],
        **json.loads(response.splitlines()[-1]),
    )
    return result, done["adapter"]


def precision_study(job, peers, launch, execute, splits, write, *, share=False):
    """Compare the fixed SFT → GRPO workflow on a shaped link, including final quality."""
    from . import banking

    if len(set(peers)) != 2 or tuple(map(len, splits)) != banking.SIZES:
        raise ValueError("expected two peers and the three BANKING77 splits")
    study = public_inputs(splits, write)
    held_out = "".join(json.dumps(x) + "\n" for x in splits[2])
    study.update(minimum_final_exact=144, trials=[])
    arms = ("fp16", "fp16-prefix") if share else ("ddp", "fp16")
    for trial, seed in enumerate((42, 43, 44)):
        for arm in arms[:: 1 if trial % 2 == 0 else -1]:
            codec = "ddp" if arm == "ddp" else "fp16"
            spec = _spec(job, peers, codec, f"public-{seed}", pretrained=True)
            cfg = spec["train"]
            if arm == "fp16-prefix":
                cfg.update(prefix_sharing=True, output=cfg["output"] + "-prefix")
            cfg.update(seed=seed, steps=144)
            sft, adapter = _measured_stage(spec, peers, launch, execute, held_out)
            policy_config(cfg, adapter, cfg["output"] + "-policy")
            cfg.update(steps=8, checkpoint_every=4)
            policy, _ = _measured_stage(spec, peers, launch, execute, held_out)
            if policy["initial_adapter_sha256"] != sft["adapter_sha256"]:
                raise RuntimeError("policy did not start from its own supervised export")
            row = dict(seed=seed, arm=arm, sft=sft, grpo=policy)
            print("Completed precision trial", json.dumps(row, allow_nan=False), flush=True)
            study["trials"].append(row)
    return study

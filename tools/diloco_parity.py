#!/usr/bin/env python3
"""Compare Blood's two-replica DiLoCo checkpoints with an independent CPU oracle."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from hematrain.config import Train  # noqa: E402
from hematrain.data import BatchStream, JsonlDataset  # noqa: E402
from hematrain.model import load  # noqa: E402


def make_job(root: Path, port: int, *, grpo: bool = False) -> dict:
    example = "grpo.json" if grpo else "local.json"
    job = json.loads((ROOT / "examples" / example).read_text(encoding="utf-8"))
    job["cluster"].update(replica_workers=1, workers=2, port=port, retries=0)
    job["train"].update(
        data=str(ROOT / job["train"]["data"]),
        output=str(root / "run"),
        model="tiny",
        strategy="diloco",
        device="cpu",
        dtype="float32",
        steps=6,
        local_steps=2,
        outer_lr=0.7,
        outer_momentum=0.9,
        checkpoint_every=2,
        keep_last=3,
        prefetch=0,
    )
    if grpo:
        job["train"]["adapter"] = str(ROOT / job["train"]["adapter"])
    return job


def trainable(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def clone_adapter(model):
    return {name: value.detach().cpu().clone() for name, value in trainable(model).items()}


def rank_groups(dataset, tokenizer, cfg, rank, accumulation, micro_batch):
    """Independently track the global cursor while consuming this rank's batches."""
    stream = BatchStream(
        dataset,
        tokenizer,
        mode=cfg.mode,
        max_length=cfg.max_length,
        batch_size=micro_batch,
        seed=cfg.seed,
        prefetch=0,
    )
    epoch, cursor = 0, 0
    width = 2 * accumulation * micro_batch
    while True:
        batches = stream.batches(epoch=epoch, cursor=cursor, rank=rank, world_size=2, drop_last=True)
        try:
            while cursor + width <= len(dataset):
                group = [next(batches) for _ in range(accumulation)]
                cursor += width
                if group[-1]["next_cursor"] != cursor:
                    raise AssertionError("unexpected batch cursor")
                yield group
        finally:
            batches.close()
        epoch, cursor = epoch + 1, 0


def inner_step(model, optimizer, batches, clip):
    """Compute token-mean causal CE independently of the distributed training loop."""
    count = sum(int(batch["labels"][:, 1:].ne(-100).sum()) for batch in batches)
    if not count:
        raise ValueError("empty target tokens")
    optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        logits = (
            model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            .logits[:, :-1]
            .float()
        )
        labels = batch["labels"][:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
        (loss / count).backward()
    torch.nn.utils.clip_grad_norm_(list(trainable(model).values()), clip, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def outer_step(anchor, replicas, optimizer):
    """Apply the mean anchor-minus-endpoint pseudo-gradient on the anchor."""
    anchor_params = trainable(anchor)
    replica_params = [trainable(replica) for replica in replicas]
    for name, value in anchor_params.items():
        value.grad = torch.stack([value.detach() - p[name].detach() for p in replica_params]).mean(0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for replica in replica_params:
        for name, value in anchor_params.items():
            replica[name].copy_(value)


def max_difference(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("adapter keys differ or are empty")
    result = 0.0
    for name in left:
        a, b = left[name], right[name]
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError(f"invalid adapter tensor {name}")
        result = max(result, float((a - b).abs().max()))
    return result


def policy_logits(model, ids, mask, *, keep):
    """Uncached prefix with an independent check of the entire output projection."""
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    args = dict(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
    # Changing the row count changes CPU GEMM rounding. At near-zero first
    # moments that can change an Adam update substantially. Use the same
    # projection shape for the trajectory and separately validate the logits.
    projected = model(**args, logits_to_keep=keep).logits.float()
    with torch.no_grad():
        full = model(**args).logits[:, -keep:].float()
        torch.testing.assert_close(projected, full, atol=2e-6, rtol=2e-4)
    return projected


@torch.no_grad()
def sample_grpo(model, reference, tokenizer, batch, cfg):
    """Independent sampler for the single-token numeric fixture used here."""
    if cfg.max_new_tokens != 1:
        raise ValueError("the GRPO parity fixture requires one completion token")
    answers = batch["answers"]
    if any(len(answer.strip()) != 1 or answer.strip() not in "0123456789" for answer in answers):
        raise ValueError("the GRPO parity fixture requires single-digit answers")
    model.eval()
    reference.eval()
    prompts, masks = batch["input_ids"], batch["attention_mask"]
    # Evaluate each prompt once, then sample all generations in prompt-major order.
    logps = F.log_softmax(policy_logits(model, prompts, masks, keep=1)[:, -1] / cfg.temperature, dim=-1)
    logps = logps.repeat_interleave(cfg.generations, dim=0)
    tokens = torch.multinomial(logps.exp(), 1)
    old = logps.gather(1, tokens).squeeze(1)
    ids = torch.cat((prompts.repeat_interleave(cfg.generations, dim=0), tokens), dim=1)
    mask = torch.cat((masks.repeat_interleave(cfg.generations, dim=0), torch.ones_like(tokens)), dim=1)
    texts = [tokenizer.decode(row, skip_special_tokens=True).strip() for row in tokens.tolist()]
    # With one character per completion and a single-digit target, exact match
    # is the only possible nonzero reward under the numeric fixture's scorer.
    rewards = torch.tensor(
        [float(text == answers[i // cfg.generations].strip()) for i, text in enumerate(texts)]
    ).reshape(-1, cfg.generations)
    centered = rewards - rewards.mean(1, keepdim=True)
    std = rewards.std(1, unbiased=False, keepdim=True)
    advantages = (centered / (std + 1e-4)).reshape(-1)
    ref_logits = policy_logits(reference, ids, mask, keep=2)[:, -2]
    ref = F.log_softmax(ref_logits / cfg.temperature, dim=-1).gather(1, tokens).squeeze(1)
    return ids, mask, tokens, old, ref, advantages, std


def grpo_inner_step(model, optimizer, batches, reference, tokenizer, cfg):
    """Fresh rollouts per local batch, reused across independent policy updates."""
    rollouts = [sample_grpo(model, reference, tokenizer, batch, cfg) for batch in batches]
    for _ in range(cfg.policy_updates):
        optimizer.zero_grad(set_to_none=True)
        for ids, mask, tokens, old, ref, advantages, _std in rollouts:
            logits = policy_logits(model, ids, mask, keep=2)[:, -2]
            new = F.log_softmax(logits / cfg.temperature, dim=-1).gather(1, tokens).squeeze(1)
            ratio = (new - old).clamp(max=80).exp()
            clipped = ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
            objective = torch.minimum(ratio * advantages, clipped * advantages)
            delta = ref - new
            kl = delta.clamp(max=80).exp() - delta - 1
            ((-objective + cfg.beta * kl).mean() / len(rollouts)).backward()
        torch.nn.utils.clip_grad_norm_(
            list(trainable(model).values()), cfg.clip, error_if_nonfinite=True
        )
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return sum(int((rollout[-1] > 0).sum()) for rollout in rollouts)


def grpo_oracle(job):
    raw = {
        k: v for k, v in job["train"].items() if k not in ("local_steps", "outer_lr", "outer_momentum")
    }
    raw["strategy"] = "ddp"
    cfg = Train.parse(raw)
    if cfg.mode != "grpo" or cfg.kl_reference != "initial" or not cfg.adapter or not cfg.beta:
        raise ValueError("GRPO parity requires a warm-start initial KL reference")
    anchor, tokenizer = load(cfg)
    anchor.eval()
    reference = copy.deepcopy(anchor).eval()
    replicas = [copy.deepcopy(anchor).eval() for _ in range(2)]
    inner = [
        torch.optim.AdamW(list(trainable(replica).values()), lr=cfg.lr, weight_decay=0.0)
        for replica in replicas
    ]
    outer = torch.optim.SGD(
        list(trainable(anchor).values()),
        lr=job["train"]["outer_lr"],
        momentum=job["train"]["outer_momentum"],
        nesterov=True,
    )
    # Each process maintains its own RNG stream across rollout batches.
    rng = [torch.Generator().manual_seed(cfg.seed + rank).get_state() for rank in range(2)]
    initial = clone_adapter(anchor)
    expected, divergence, informative = {}, [], []
    cluster = job["cluster"]
    accumulation = cluster["global_batch"] // (2 * cluster["micro_batch"])
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        streams = [
            rank_groups(dataset, tokenizer, cfg, rank, accumulation, cluster["micro_batch"])
            for rank in range(2)
        ]
        try:
            for step in range(1, cfg.steps + 1):
                for rank, (model, optimizer, batches) in enumerate(
                    zip(replicas, inner, streams, strict=True)
                ):
                    group = next(batches)
                    with torch.random.fork_rng(devices=[]):
                        torch.set_rng_state(rng[rank])
                        informative.append(
                            grpo_inner_step(model, optimizer, group, reference, tokenizer, cfg)
                        )
                        rng[rank] = torch.get_rng_state()
                if step % job["train"]["local_steps"] == 0:
                    divergence.append(
                        max_difference(clone_adapter(replicas[0]), clone_adapter(replicas[1]))
                    )
                    outer_step(anchor, replicas, outer)
                    expected[step] = clone_adapter(anchor)
        finally:
            for stream in streams:
                stream.close()
    change = max_difference(initial, expected[cfg.steps])
    if not sum(informative) or not divergence or min(divergence) <= 1e-7 or change <= 1e-7:
        raise AssertionError("GRPO oracle did not produce informative, distinct local updates")
    return expected, {
        "local_endpoint_max_differences": divergence,
        "initial_to_final_max_change": change,
        "informative_groups": sum(informative),
        "checked_full_vocabulary_projection": True,
        "rollout_batches_per_rank": cfg.steps,
        "policy_updates_per_batch": cfg.policy_updates,
    }


def oracle(job):
    if job["train"].get("mode") == "grpo":
        return grpo_oracle(job)
    # Only the existing model and data definitions are shared with the trainer.
    # The inner loop, reduction, optimizer and checkpoint trajectory are independent.
    raw = {
        k: v for k, v in job["train"].items() if k not in ("local_steps", "outer_lr", "outer_momentum")
    }
    raw["strategy"] = "ddp"
    cfg = Train.parse(raw)
    anchor, tokenizer = load(cfg)
    anchor.train()
    replicas = [copy.deepcopy(anchor).train() for _ in range(2)]
    inner = [
        torch.optim.AdamW(list(trainable(replica).values()), lr=cfg.lr, weight_decay=0.0)
        for replica in replicas
    ]
    outer = torch.optim.SGD(
        list(trainable(anchor).values()),
        lr=job["train"]["outer_lr"],
        momentum=job["train"]["outer_momentum"],
        nesterov=True,
    )
    initial = clone_adapter(anchor)
    expected, divergence = {}, []
    cluster = job["cluster"]
    accumulation = cluster["global_batch"] // (2 * cluster["micro_batch"])
    with JsonlDataset(cfg.data, cfg.shards) as dataset:
        streams = [
            rank_groups(dataset, tokenizer, cfg, rank, accumulation, cluster["micro_batch"])
            for rank in range(2)
        ]
        try:
            for step in range(1, cfg.steps + 1):
                for model, optimizer, batches in zip(replicas, inner, streams, strict=True):
                    inner_step(model, optimizer, next(batches), cfg.clip)
                if step % job["train"]["local_steps"] == 0:
                    divergence.append(
                        max_difference(clone_adapter(replicas[0]), clone_adapter(replicas[1]))
                    )
                    outer_step(anchor, replicas, outer)
                    expected[step] = clone_adapter(anchor)
        finally:
            for stream in streams:
                stream.close()
    change = max_difference(initial, expected[cfg.steps])
    if not divergence or min(divergence) <= 1e-7 or change <= 1e-7:
        raise AssertionError("oracle did not produce nontrivial distinct local updates")
    return expected, {
        "local_endpoint_max_differences": divergence,
        "initial_to_final_max_change": change,
    }


def run_launcher(job, root, launcher):
    port = job["cluster"]["port"]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    spec = root / "job.json"
    spec.write_text(json.dumps(job), encoding="utf-8")
    env = dict(
        os.environ,
        HEMATRAIN_PYTHON=sys.executable,
        HEMATRAIN_INDEXER=str(launcher),
        PYTHONPATH=str(ROOT),
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [str(launcher), "run", str(spec)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=240)
    except subprocess.TimeoutExpired as exc:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
        raise RuntimeError("launcher timed out") from exc
    if proc.returncode:
        raise RuntimeError(f"launcher exit {proc.returncode}\n{stdout[-3000:]}\n{stderr[-8000:]}")
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"event"')]
    ready = [e for e in events if e["event"] == "ready"]
    steps = [e["step"] for e in events if e["event"] == "step"]
    done = [e for e in events if e["event"] == "done"]
    if len(ready) != 1 or ready[0]["world"] != 2 or len(done) != 1 or steps != [2, 4, 6]:
        raise RuntimeError("unexpected launcher events")
    return Path(job["train"]["output"])


def read_checkpoints(output):
    result = {}
    for folder in (output / "checkpoints").glob("blood-ckpt-*"):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        state_path = folder / "state.pt"
        with state_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["sha256"] or state_path.stat().st_size != manifest["size"]:
            raise RuntimeError(f"checkpoint integrity mismatch: {folder.name}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        step = state["step"]
        if step != manifest["step"] or step in result:
            raise RuntimeError("invalid or duplicate checkpoint step")
        result[step] = state["adapter_state"]
    if set(result) != {2, 4, 6}:
        raise RuntimeError(f"expected checkpoints 2, 4, 6, got {sorted(result)}")
    return result


def compare(expected, actual, atol, rtol):
    rows = []
    for step, reference in sorted(expected.items()):
        observed = actual[step]
        diff = max_difference(reference, observed)
        passed = all(
            torch.allclose(reference[key], observed[key], atol=atol, rtol=rtol) for key in reference
        )
        rows.append({"step": step, "passed": passed, "max_adapter_abs_diff": diff})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=ROOT / "bin/hematrain")
    parser.add_argument("--port", type=int, default=29402)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--grpo", action="store_true", help="compare the warm-start GRPO fixture")
    parser.add_argument(
        "--oracle-only", action="store_true", help="self-test the oracle without launching ranks"
    )
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be unprivileged")
    atol, rtol = 2e-6, 2e-4
    report = {
        "passed": False,
        "device": "cpu",
        "mode": "grpo" if args.grpo else "sft",
        "steps": 6,
        "local_steps": 2,
        "outer_lr": 0.7,
        "outer_momentum": 0.9,
        "atol": atol,
        "rtol": rtol,
    }
    try:
        torch.set_num_threads(1)
        with TemporaryDirectory(prefix="hematrain-diloco-parity-") as folder:
            root = Path(folder)
            job = make_job(root, args.port, grpo=args.grpo)
            expected, report["oracle"] = oracle(job)
            if args.oracle_only:
                report["oracle_only"] = True
                report["passed"] = set(expected) == {2, 4, 6}
            else:
                output = run_launcher(job, root, args.launcher.resolve(strict=True))
                report["checkpoints"] = compare(expected, read_checkpoints(output), atol, rtol)
                report["passed"] = all(row["passed"] for row in report["checkpoints"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

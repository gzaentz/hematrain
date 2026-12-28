"""Paired CPU GRPO policy steps. TRL objective only, not the TRL training loop."""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from datetime import timedelta
from importlib.metadata import distribution, version
from pathlib import Path
from statistics import median
from unittest.mock import patch

from .compare import ATOL, RTOL, write_new
from .crossover import worker_source_digest
from .pretrained import MODEL, REVISION, read_model

ARMS = ("hematrain", "trl_objective")
MAX_LOGP, MAX_ADAPTER = 2e-4, 1e-3
SETTINGS = dict(
    temperature=1.25,
    beta=0.02,
    clip_epsilon=0.2,
    lr=5e-5,
    generations=4,
    max_new_tokens=4,
    policy_updates=2,
)


def order(trial, step):
    return ARMS if (trial + step) % 2 == 0 else ARMS[::-1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_digest(values):
    h = hashlib.sha256()
    for value in values:
        t = value.detach().cpu().contiguous()
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def rollout_digest(r):
    return tensor_digest((r.input_ids, r.attention_mask, r.completion_mask, r.rewards, r.advantages))


def rejection(row):
    if len(set(row["rollouts"].values())) != 1:
        return "sampled actions, masks, rewards or advantages differ"
    if any(not 0 <= v <= MAX_LOGP for v in row["logp_gaps"].values()):
        return "old or reference log probabilities differ"
    if not 0 <= row["adapter_error"]["relative_l2"] <= MAX_ADAPTER:
        return "adapter relative L2 error exceeds tolerance"
    a, b = (row["losses"][k] for k in ARMS)
    if any(
        not (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL))
        for x, y in zip(a, b, strict=True)
    ):
        return "GRPO losses differ"
    return None


def adapter_error(actual, expected):
    import torch

    diff = torch.cat(
        [(a.detach() - b.detach()).reshape(-1) for a, b in zip(actual, expected, strict=True)]
    )
    target = torch.cat([b.detach().reshape(-1) for b in expected])
    relative = (diff.norm() / target.norm().clamp_min(1e-12)).item()
    return dict(relative_l2=relative, max_abs=diff.abs().max().item(), elements=diff.numel())


def objective_trainer(model, tokenizer, cfg, output):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from hematrain.grpo import score_answer

    def reward(completions, answer, **_):
        return [score_answer(text, label) for text, label in zip(completions, answer, strict=True)]

    if version("trl") != "1.20.0":
        raise ValueError("requires pinned TRL 1.20.0")
    # The public constructor installs TRL's fused LM head, creates its frozen
    # PEFT reference and initializes Accelerate on the existing process group.
    args = GRPOConfig(
        output_dir=str(output),
        use_cpu=True,
        bf16=False,
        fp16=False,
        per_device_train_batch_size=2 * cfg.generations,
        gradient_accumulation_steps=1,
        learning_rate=cfg.lr,
        weight_decay=0.0,
        max_grad_norm=cfg.clip,
        lr_scheduler_type="constant",
        activation_checkpointing=False,
        dataloader_pin_memory=False,
        max_completion_length=cfg.max_new_tokens,
        num_generations=cfg.generations,
        num_iterations=cfg.policy_updates,
        loss_type="grpo",
        importance_sampling_level="token",
        temperature=cfg.temperature,
        beta=cfg.beta,
        epsilon=cfg.clip_epsilon,
        use_bias_correction_kl=False,
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        seed=cfg.seed,
        use_vllm=False,
    )
    rows = (Path(cfg.data) / "train.jsonl").read_text().splitlines()
    trainer = GRPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list([json.loads(r) for r in rows]),
        reward_funcs=reward,
        processing_class=tokenizer,
    )
    if (
        trainer.model is not model
        or trainer.accelerator.num_processes != 2
        or "ref" not in model.peft_config
    ):
        raise ValueError("expected a two-worker TRL learner with the initial LoRA reference")
    trainer.current_gradient_accumulation_steps = 1
    return trainer


class Capture:
    def __init__(self):
        self.rollouts = []

    def observe(self, rollout):
        self.rollouts.append(rollout)


def probe_loss(model, cfg, trainer, inputs, rollout, probes):
    """Hold TRL weights fixed. Separate scoring drift from objective drift."""
    import torch

    from hematrain.grpo import _selected_logps, grpo_objective

    scores = []
    original = trainer._get_per_token_logps_and_entropies

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        scores.append(result[0])
        return result

    with patch.object(trainer, "_get_per_token_logps_and_entropies", capture):
        loss = trainer.compute_loss(model, inputs)
    (current,) = scores
    # Stop at the token scores without writing any model parameter gradients.
    (expected,) = torch.autograd.grad(loss, current, retain_graph=True)
    leaf = current.detach().requires_grad_()
    options = dict(clip_epsilon=cfg.clip_epsilon, beta=cfg.beta)
    matched, _ = grpo_objective(leaf, rollout, **options)
    (actual,) = torch.autograd.grad(matched, leaf)
    # Same policy, history, reference, advantages and old log probabilities.
    # Change only the current scoring forward before taking this Adam step.
    with torch.no_grad():
        n = rollout.completion_mask.size(1)
        logits = model.module(
            input_ids=rollout.input_ids,
            attention_mask=rollout.attention_mask,
            use_cache=False,
            logits_to_keep=n + 1,
        ).logits
        ordinary = _selected_logps(logits[:, -n - 1 : -1], rollout.input_ids[:, -n:], cfg.temperature)
        rescored, _ = grpo_objective(ordinary, rollout, **options)
        valid = rollout.completion_mask
        probes.append(
            dict(
                matched_loss=matched.item(),
                max_score_grad_gap=(expected - actual).abs().max().item(),
                ordinary_loss=rescored.item(),
                max_current_gap=(ordinary - current).abs()[valid].max().item(),
            )
        )
    return loss


def reference_step(model, base, tokenizer, batches, optimizer, cfg, trainer, probes=None):
    """Same sampler, frozen initial reference and AdamW; independent DDP loss."""
    import torch
    from trl.trainer.utils import use_adapter

    from hematrain.grpo import make_rollout
    from hematrain.training import _policy, decode_group

    def forward(ids, mask):
        return _policy(model, ids, mask, keep=cfg.max_new_tokens + 1)

    def decode(ids, mask, cache):
        return decode_group(model, ids, mask, cache, cfg.generations)

    rollouts = []
    for batch in batches:
        r = make_rollout(
            forward,
            batch["input_ids"],
            batch["attention_mask"],
            batch["answers"],
            tokenizer,
            num_generations=cfg.generations,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            decode_forward=decode,
            skip_finished=True,
        )
        with torch.no_grad(), use_adapter(base, adapter_name="ref"):
            ref_logps, _, _ = trainer._get_per_token_logps_and_entropies(
                model, r.input_ids, r.attention_mask, r.completion_mask.size(1)
            )
            r.ref_logps = ref_logps.masked_fill(~r.completion_mask, 0)
        rollouts.append(r)
    losses = []
    for _ in range(cfg.policy_updates):
        for r in rollouts:
            inputs = dict(
                prompt_ids=r.input_ids[:, : r.prompt_length],
                prompt_mask=r.attention_mask[:, : r.prompt_length],
                completion_ids=r.input_ids[:, r.prompt_length :],
                completion_mask=r.completion_mask.long(),
                old_per_token_logps=r.old_logps,
                ref_per_token_logps=r.ref_logps,
                advantages=r.advantages,
            )
            loss = (
                trainer.compute_loss(model, inputs)
                if probes is None
                else probe_loss(model, cfg, trainer, inputs, r, probes)
            )
            losses.append(loss.detach().clone())
            (loss / len(rollouts)).backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg.clip, error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return rollouts, losses


def run(rank, folder, model_path, adapter, steps, repeats, output, probe_rows=False):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from hematrain import training
    from hematrain.config import Train
    from hematrain.data import BatchStream, JsonlDataset
    from hematrain.distributed import wrap
    from hematrain.model import load

    cfg = Train(
        data=str(folder),
        output=str(folder),
        model=str(model_path),
        adapter=str(adapter),
        steps=steps,
        mode="grpo",
        seed=42,
        max_length=96,
        prefix_sharing=not probe_rows,
        prefetch=0,
        **SETTINGS,
    )
    base, tokenizer = load(cfg)
    # Share immutable backbone storage. LoRA parameters remain independent.
    memo = {id(p): p for p in base.parameters() if not p.requires_grad}
    memo.update({id(b): b for b in base.buffers()})
    ref = copy.deepcopy(base, memo)
    ref.delete_adapter("reference")
    trainer = objective_trainer(ref, tokenizer, cfg, output)

    class PositionedPolicy(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        @property
        def config(self):
            return self.policy.config

        def forward(self, input_ids, attention_mask, **kwargs):
            if "position_ids" not in kwargs:
                kwargs["position_ids"] = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
            return self.policy(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    device = torch.device("cpu")
    hm = wrap(base, cfg, device, {}).eval()
    rm = DDP(
        PositionedPolicy(ref),
        init_sync=False,
        forward_sync_buffers=False,
        gradient_as_bucket_view=True,
        batched_grad_copy=True,
    ).eval()
    models = dict(hematrain=hm, trl_objective=rm)
    params = {k: [p for p in m.parameters() if p.requires_grad] for k, m in models.items()}
    initial = [p.detach().clone() for p in params["hematrain"]]
    if not all(torch.equal(a, b) for a, b in zip(initial, params["trl_objective"], strict=True)):
        raise ValueError("different starting adapters")
    with JsonlDataset(str(folder), cfg.shards) as ds:
        stream = BatchStream(
            ds,
            tokenizer,
            mode="grpo",
            max_length=cfg.max_length,
            batch_size=2,
            seed=cfg.seed,
            prefetch=0,
        )
        iterator = stream.batches(epoch=0, rank=rank, world_size=2, drop_last=True)
        try:
            batches = [next(iterator) for _ in range(steps)]
        finally:
            iterator.close()
    records = []
    original = training.grpo_objective
    for trial in range(repeats):
        with torch.no_grad():
            for ps in params.values():
                for p, start in zip(ps, initial, strict=True):
                    p.copy_(start)
        opts = {k: torch.optim.AdamW(ps, lr=cfg.lr, weight_decay=0.0) for k, ps in params.items()}
        for step, batch in enumerate(batches):
            captures, losses, timing = {}, {}, {}
            probes = [] if probe_rows else None
            for arm in order(trial, step):
                torch.manual_seed(cfg.seed + trial * 1000 + step * 2 + rank)
                capture = Capture()
                local_losses = []

                def observe_loss(*args, log=local_losses, **kwargs):
                    loss, metrics = original(*args, **kwargs)
                    log.append(loss.detach().clone())
                    return loss, metrics

                dist.barrier()
                wall, cpu = time.perf_counter(), time.process_time()
                if arm == "hematrain":
                    with patch.object(training, "grpo_objective", observe_loss):
                        training.rl_step(
                            hm, base, tokenizer, [batch], opts[arm], cfg, device, measurement=capture
                        )
                    rs = capture.rollouts
                else:
                    rs, local_losses = reference_step(
                        rm, ref, tokenizer, [batch], opts[arm], cfg, trainer, probes
                    )
                cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
                timing[arm] = [wall, cpu]
                if len(rs) != 1 or len(local_losses) != cfg.policy_updates:
                    raise ValueError("missing rollout or policy updates")
                captures[arm], losses[arm] = rs[0], [x.item() for x in local_losses]
            a, b = (captures[k] for k in ARMS)
            logp_gaps = {
                field: (getattr(a, field) - getattr(b, field)).abs().max().item()
                for field in ("old_logps", "ref_logps")
            }
            # Gather only digests and aggregates. Never save decoded prompts or answers.
            local = dict(
                rollouts={k: rollout_digest(r) for k, r in captures.items()},
                logp_gaps=logp_gaps,
                losses=losses,
                actions=int(a.completion_mask.sum()),
                completions=a.completion_mask.shape[0],
                rewards=a.rewards.tolist(),
                adapter_error=adapter_error(params[ARMS[0]], params[ARMS[1]]),
            )
            if probe_rows:
                local["probes"] = probes
            parts = [None, None]
            dist.all_gather_object(parts, (local, timing))
            values, clocks = zip(*parts, strict=True)
            records.append(
                dict(
                    trial=trial,
                    step=step,
                    warmup=step < min(2, steps - 1),
                    order=order(trial, step),
                    ranks=values,
                    **({} if probe_rows else {"seconds": clocks}),
                )
            )
            for peer, entry in enumerate(values):
                reason = rejection(entry)
                if reason:
                    return rejected(records, peer, reason)
        if rank == 0:
            print(f"Verified paired trial {trial + 1}/{repeats}", flush=True)
    return dict(accepted=True, records=records)


def rejected(records, rank, reason):
    diagnostic = dict(
        accepted=False,
        rank=rank,
        reason=reason,
        records=[{k: v for k, v in row.items() if k != "seconds"} for row in records],
    )
    # Keep nonfinite failures readable in strict JSON. Only rejected traces
    # may replace a failed numeric value with its literal name.
    return json.loads(json.dumps(diagnostic), parse_constant=str)


def summarize(records):
    # Add the slower worker time at every step, including any DDP wait.
    # Process CPU seconds are additive across ranks and provide a second clock.
    result = {}
    for index, (key, reduce) in enumerate((("wall", max), ("cpu", sum))):
        windows = {}
        ratios = []
        for row in records:
            if row["warmup"]:
                continue
            elapsed = [reduce(r[k][index] for r in row["seconds"]) for k in ARMS]
            if any(not 0 < v < math.inf for v in elapsed):
                raise ValueError("invalid GRPO timing")
            ratios.append(elapsed[1] / elapsed[0])
            total = windows.setdefault(row["trial"], [0.0, 0.0])
            for k, t in enumerate(elapsed):
                total[k] += t
        paired = [b / a for a, b in windows.values()]
        result[key] = dict(
            ratios=paired,
            median=median(paired),
            wins=sum(r > 1 for r in paired),
            step_median=median(ratios),
            step_wins=sum(r > 1 for r in ratios),
        )
    return result


def worker(rank, root, folder, model, adapter, steps, repeats, probe_rows=False):
    import torch
    import torch.distributed as dist

    from hematrain.network import bind_fabric

    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        ACCELERATE_USE_CPU="true",
        MASTER_ADDR="127.0.0.1",
    )
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=10),
    )
    try:
        result = run(rank, folder, model, adapter, steps, repeats, root / f"trl-{rank}", probe_rows)
        if rank == 0:
            write_new(root / "result.json", result)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "adapter", "data", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--steps", type=int, default=8, help="paired batches per trial including up to two warmups"
    )
    p.add_argument("--repeats", type=int, default=6, help="even number of trials")
    p.add_argument(
        "--probe-rows",
        action="store_true",
        help="disable sharing and compare fixed-weight scores and objective gradients without timing",
    )
    args = p.parse_args()
    if not 1 <= args.steps <= 8 or args.repeats < 2 or args.repeats % 2:
        p.error("one to eight steps and an even repeat count of at least two are required")
    failure = args.report.with_name(args.report.stem + "-rejected.json")
    if any(map(os.path.lexists, (args.report, failure))) or not args.report.parent.is_dir():
        p.error("use a new report in an existing directory")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from .report import BANK_RL_HASH

    if digest(args.data / "train.jsonl") != BANK_RL_HASH:
        p.error("use the verified public BANKING77 policy split only")
    read_model(args.model)
    from torch.multiprocessing import spawn

    import hematrain

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spawn(
            worker,
            args=(
                root,
                args.data.resolve(),
                args.model.resolve(),
                args.adapter.resolve(),
                args.steps,
                args.repeats,
                args.probe_rows,
            ),
            nprocs=2,
        )
        result = json.loads((root / "result.json").read_text())
    hardware = (
        subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine()
    )
    result["environment"] = dict(
        scope="HemaTrain rl_step vs TRL compute_loss on DDP with a shared sampler",
        model=MODEL,
        revision=REVISION,
        backend="gloo",
        device="cpu",
        dtype="float32",
        python=platform.python_version(),
        platform=platform.platform(),
        hardware=hardware,
        runtime=hematrain.__version__,
        versions={k: version(k) for k in ("torch", "trl", "transformers", "peft", "accelerate")},
        worker_source_sha256=worker_source_digest(Path(hematrain.__file__).parent),
        benchmark_source_sha256=digest(__file__),
        trl_source_sha256={
            name: digest(distribution("trl").locate_file("trl/trainer/" + name))
            for name in ("grpo_trainer.py", "utils.py")
        },
        data_sha256=digest(args.data / "train.jsonl"),
        adapter_sha256=digest(args.adapter / "adapter_model.safetensors"),
        workers=2,
        threads=1,
        steps=args.steps,
        global_prompts=4,
        settings=SETTINGS,
        repeats=args.repeats,
        seed=42,
        probe_rows=args.probe_rows,
        prefix_sharing=not args.probe_rows,
    )
    if not result["accepted"]:
        write_new(failure, result)
        raise SystemExit(
            f"Rejected at batch {len(result['records'])} on rank {result['rank']}: {result['reason']}. See {failure}"
        )
    if not args.probe_rows:
        result["summary"] = summarize(result["records"])
    write_new(args.report, result)


if __name__ == "__main__":
    main()

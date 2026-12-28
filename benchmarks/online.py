"""Full online GRPO comparison on the two disposable guests from docs/vm-lab.md."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import threading
import time
import uuid
from importlib.metadata import distribution
from pathlib import Path
from statistics import median

from hematrain.config import Train, decode
from hematrain.data import _Permutation

from . import guest, peer_launch
from .compare import launch_native, write_new
from .crossover import check_peer_digests, linux_boot_digest, peer_plan
from .policy_steps import SETTINGS, digest, tensor_digest
from .pretrained import DIGESTS, directory_identity, evaluate, public_splits, read_model
from .remote_reference import dependencies

SEEDS = tuple(range(42, 48))
TARGET = 144
PROMPTS = 32
BATCH = 4
GROUP = 4
STEPS = PROMPTS // BATCH
SHARD = "4bffd5adf45d94e7748bb54ea2e42ec5ced9677ce9d35a6858e8d32b7138740c"


def check(ok, message):
    if not ok:
        raise ValueError(f"online GRPO: {message}")


def schedule(seed, rank, epochs=1):
    """The native stream stripes positions, while TRL shards contiguous minibatches."""
    batches = []
    for epoch in range(epochs):
        perm = _Permutation(PROMPTS, seed, epoch)
        batches.extend([perm(i + rank), perm(i + rank + 2)] for i in range(0, PROMPTS, BATCH))
    return batches


def ordered_rows(cfg, tokenizer):
    path = Path(cfg.data) / "train.jsonl"
    check(digest(path) == SHARD, "unexpected rollout split")
    data = [json.loads(s) for s in path.read_text().splitlines()]
    rows = []
    epochs, remainder = divmod(cfg.steps, STEPS)
    check(epochs > 0 and not remainder, "expected complete policy epochs")
    for left, right in zip(schedule(cfg.seed, 0, epochs), schedule(cfg.seed, 1, epochs), strict=True):
        for index in left + right:
            text = data[index]["prompt"]
            ids = [tokenizer.bos_token_id, *tokenizer.encode(text, add_special_tokens=False)]
            prompt = tokenizer.bos_token + text
            check(len(ids) <= cfg.max_length and tokenizer(prompt)["input_ids"] == ids, "prompt tokens")
            rows.append(dict(prompt=prompt, answer=data[index]["answer"], index=index))
    return rows


def train_trl(cfg, rank):
    """Use TRL's native sampler, generation, loss, optimizer, scheduler and checkpointing."""
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from hematrain.distributed import agreement, replica_digest
    from hematrain.grpo import score_answer
    from hematrain.model import load

    model, tokenizer = load(cfg)
    model.delete_adapter("reference")
    began = time.perf_counter()
    agreement(replica_digest(model), torch.device("cpu"), "loaded policy tensors")
    verification = time.perf_counter() - began
    rows = ordered_rows(cfg, tokenizer)
    trace = []
    expected = schedule(cfg.seed, rank, cfg.steps // STEPS)

    def reward(prompts, completions, answer, completion_ids, index, **_):
        step = len(trace)
        check(
            step < cfg.steps and index == [i for i in expected[step] for _ in range(GROUP)],
            "prompt order",
        )
        check(len(prompts) == len(completion_ids) == len(completions) == 8, "partial rollout group")
        values = [score_answer(x, y) for x, y in zip(completions, answer, strict=True)]
        trace.append(
            dict(prompts=index[::GROUP], lengths=list(map(len, completion_ids)), rewards=values)
        )
        return values

    output = Path(cfg.output)
    if rank == 0:
        output.mkdir()
    dist.barrier()
    args = GRPOConfig(
        output_dir=str(output),
        use_cpu=True,
        bf16=False,
        fp16=False,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,
        steps_per_generation=1,
        max_steps=cfg.steps * cfg.policy_updates,
        num_iterations=cfg.policy_updates,
        learning_rate=cfg.lr,
        weight_decay=0.0,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        max_grad_norm=cfg.clip,
        activation_checkpointing=False,
        dataloader_pin_memory=False,
        max_completion_length=cfg.max_new_tokens,
        num_generations=GROUP,
        shuffle_dataset=False,
        loss_type="grpo",
        importance_sampling_level="token",
        temperature=cfg.temperature,
        beta=cfg.beta,
        epsilon=cfg.clip_epsilon,
        top_k=0,
        top_p=1.0,
        use_bias_correction_kl=False,
        scale_rewards="group",
        sync_ref_model=False,
        use_vllm=False,
        ddp_find_unused_parameters=False,
        ddp_broadcast_buffers=False,
        save_strategy="steps",
        save_steps=cfg.checkpoint_every * cfg.policy_updates,
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        seed=cfg.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        reward_funcs=reward,
        train_dataset=Dataset.from_list(rows),
    )

    def weights(adapter):
        params = [p for n, p in model.named_parameters() if f".{adapter}." in n]
        check(sum(p.numel() for p in params) == 460800, "LoRA parameter count")
        if adapter == "ref":
            check(not any(p.requires_grad for p in params), "reference must be frozen")
        return tensor_digest(params)

    began = time.perf_counter()
    initial = weights("default")
    check(initial == weights("ref"), "reference initialization")
    check(trainer.accelerator.num_processes == 2 and args.generation_batch_size == 16, "TRL topology")
    verification += time.perf_counter() - began
    trainer.train()
    check(isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel), "expected DDP")
    trainer.save_model(str(output / "export"))
    dist.barrier()
    began = time.perf_counter()
    checkpoints = []
    for step in range(args.save_steps, args.max_steps + 1, args.save_steps):
        folder = output / f"checkpoint-{step}"
        state = json.loads((folder / "trainer_state.json").read_bytes())
        check(
            state["global_step"] == step and (folder / "optimizer.pt").stat().st_size > 0, "checkpoint"
        )
        checkpoints.append(step)
    final = weights("default")
    check(
        final != initial and initial == weights("ref"), "policy or reference did not behave as expected"
    )
    check(len(trace) == cfg.steps and trainer.state.global_step == args.max_steps, "incomplete training")
    check(torch.get_num_threads() == 1, "thread count")
    return dict(
        trace=trace,
        initial=initial,
        final=final,
        reference=weights("ref"),
        updates=trainer.state.global_step,
        checkpoints=checkpoints,
        adapter_sha256=digest(output / "export" / "adapter_model.safetensors"),
        verification_seconds=verification + time.perf_counter() - began,
    )


PARENTS = {
    48: "/mnt/ht/early/adapter-000000000048",
    144: "/mnt/ht/shared/adapter-000000000144",
}
ARMS = ("hematrain", "trl")


def sources():
    return peer_launch.sources(("guest", "online", "policy_steps"))


def settings(seed, native):
    return dict(
        mode="grpo",
        strategy="ddp",
        seed=seed,
        max_length=96,
        steps=STEPS,
        checkpoint_every=4,
        timeout_seconds=240,
        prefix_sharing=native,
        **SETTINGS,
    )


def trial(seed, native, run_id, sft_steps=144):
    check(seed in SEEDS and len(run_id) == 32 and all(c in "0123456789abcdef" for c in run_id), "trial")
    name = "ht" if native else "trl"
    return dict(
        data="/opt/ht/grpo",
        model="/opt/ht/model",
        adapter=PARENTS[sft_steps],
        output=f"/mnt/ht/online-{run_id}-{name}-{seed}",
        **settings(seed, native),
    )


def worker(args):
    from hematrain.worker import watch_control

    threading.Thread(target=watch_control, args=(0,), daemon=True).start()
    os.environ.update(
        LOCAL_WORLD_SIZE="1",
        LOCAL_SIZE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    import torch.distributed as dist

    from hematrain.distributed import connect

    from .remote_reference import gather_rows

    check(tuple(args.supervised) == sources(), "controller sources differ")
    torch.set_num_threads(1)
    plan = peer_plan(args.peers, args.rank, args.port)
    cfg = Train.parse(trial(args.seed, False, args.worker, args.sft_steps))
    check(plan is not None, "expected two guests")
    connect(cfg, plan, args.rank, 0)
    try:
        versions = dependencies("trl")
        check(dist.get_backend() == "gloo", "expected Gloo")
        row = train_trl(cfg, args.rank)
        row.update(
            rank=args.rank,
            boot=linux_boot_digest().hex(),
            versions=versions,
            torch=str(torch.__version__),
            parent=digest(Path(cfg.adapter) / "adapter_model.safetensors"),
            trl_source_sha256={
                name: digest(distribution("trl").locate_file("trl/trainer/" + name))
                for name in ("grpo_trainer.py", "utils.py")
            },
        )
        ranks = gather_rows(row)
        peer_launch.publish(ranks_payload(ranks), args.rank)
    finally:
        dist.destroy_process_group()


def ranks_payload(ranks):
    match_ranks(ranks)
    check_peer_digests([r["boot"] for r in ranks])
    return dict(ranks=ranks)


def match_ranks(ranks):
    check([r["rank"] for r in ranks] == [0, 1], "missing rank")
    for key in (
        "initial",
        "reference",
        "final",
        "adapter_sha256",
        "parent",
        "versions",
        "trl_source_sha256",
        "torch",
        "updates",
        "checkpoints",
    ):
        check(ranks[0][key] == ranks[1][key], f"ranks disagree on {key}")


def grade_trl(path, snapshot, held_out):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            (root / filename).write_bytes(guest.fetch("htb", "cat", f"{path}/export/{filename}"))
        return dict(
            adapter_sha256=digest(root / "adapter_model.safetensors"),
            evaluation=evaluate(snapshot, root, held_out=held_out, batch_size=16),
        )


def launch(args):
    args.cluster = args.lab / "policy.json"
    args.model = args.model.resolve(strict=True)
    args.banking77 = args.banking77.resolve(strict=True)
    plan = peer_launch.placement(args)
    check([n["host"] for n in plan["nodes"]] == list(guest.HOSTS), "use the two-guest lab")
    cluster = dict(
        decode(args.cluster.read_text())["cluster"],
        nodes=plan["nodes"],
        workers=1,
        target_nodes=2,
        min_nodes=2,
        retries=0,
        port=plan["port"],
        global_batch=4,
        micro_batch=2,
    )
    read_model(args.model)
    base = directory_identity(DIGESTS)
    held = public_splits(args.banking77)[2]
    initial = guest.grade(PARENTS[args.sft_steps], args.model, held, args.sft_steps, None, base)
    run_id = uuid.uuid4().hex
    data = dict(
        parent=initial,
        sources=list(sources()),
        minimum_final_exact=TARGET,
        settings=SETTINGS,
        input_sha256=SHARD,
        trials=[],
    )
    if args.sft_steps == 48:
        events = guest.events(args.lab, "early")
        check(events[-1].get("adapter") == PARENTS[48], "expected the one-epoch SFT export")
        data["supervised"] = events
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "job.json"
        for i, seed in enumerate(SEEDS):
            pair = dict(seed=seed, order=list(ARMS[:: 1 if i % 2 == 0 else -1]))
            for name in pair["order"]:
                native = name == "hematrain"
                cfg = trial(seed, native, run_id, args.sft_steps)
                if native:
                    spec.write_text(json.dumps(dict(cluster=cluster, train=cfg)))
                    started = time.perf_counter()
                    events = launch_native(
                        [args.launcher, "run", spec], env=os.environ.copy(), timeout=args.timeout
                    )
                    elapsed = time.perf_counter() - started
                    (ready,) = [e for e in events if e["event"] == "ready"]
                    dest = cfg["output"] + "/adapter-000000000008"
                    check(events[-1].get("adapter") == dest, "missing native export")
                    result = dict(
                        ready=ready,
                        boots=[e for e in events if e["event"] == "guest_boot"],
                        steps=[e for e in events if e["event"] == "step"],
                        done=events[-1],
                    )
                    score = guest.grade(dest, args.model, held, STEPS, ready["fingerprint"], base)
                else:
                    commands = peer_launch.ssh_commands(
                        args,
                        plan,
                        data["sources"],
                        [
                            "benchmarks.online",
                            "--worker",
                            run_id,
                            "--seed",
                            str(seed),
                            "--sft-steps",
                            str(args.sft_steps),
                        ],
                    )
                    started = time.perf_counter()
                    result = peer_launch.collect(commands, args.timeout)
                    elapsed = time.perf_counter() - started
                    score = grade_trl(cfg["output"], args.model, held)
                pair[name] = dict(**result, **score, seconds=elapsed)
                print(seed, name, round(elapsed, 2), score["evaluation"]["exact_with_eos"], flush=True)
            data["trials"].append(pair)
            check_pair(pair, initial, data["sources"][0])
            print("Verified online pair", i + 1, flush=True)
    return data


def check_pair(pair, initial, worker):
    a, b = (pair[n] for n in ARMS)
    ranks = b["ranks"]
    check_peer_digests([r["boot"] for r in ranks])
    check(
        sorted(x["digest"] for x in a["boots"]) == sorted(r["boot"] for r in ranks)
        and all(x["threads"] == 1 and x["source"] == worker for x in a["boots"]),
        "boot or thread mismatch",
    )
    return check_training(pair, initial)


def check_training(pair, initial, *, epochs=1):
    from .pretrained import pinned_workload
    from .remote_reference import DEPENDENCIES
    from .report import adapter_identity, check_scores

    seed = pair["seed"]
    a, b = (pair[n] for n in ARMS)
    ranks = b["ranks"]
    match_ranks(ranks)
    batches = STEPS * epochs
    updates = batches * SETTINGS["policy_updates"]
    first = ranks[0]
    for r in ranks:
        check(
            r["parent"] == initial["adapter_sha256"] and r["versions"]["trl"] == "1.20.0",
            "initial adapter",
        )
        check(
            r["updates"] == updates and r["checkpoints"] == list(range(8, updates + 1, 8)),
            "TRL update count",
        )
        check(r["initial"] == r["reference"] != r["final"], "TRL reference changed")
        check(r["adapter_sha256"] == b["adapter_sha256"], "TRL export changed")
        check(
            [t["prompts"] for t in r["trace"]] == schedule(seed, r["rank"], epochs),
            "TRL prompt assignment",
        )
        for item in r["trace"]:
            check(
                len(item["lengths"]) == len(item["rewards"]) == 8
                and all(1 <= v <= 4 for v in item["lengths"])
                and set(item["rewards"]) <= {0, 1},
                "TRL actions",
            )
    runtime = dict(torch=first["torch"], dependencies={k: first["versions"][k] for k in DEPENDENCIES})
    cfg = Train(data="data", model="model", output="out", **dict(settings(seed, True), steps=batches))
    ident = pinned_workload(
        cfg,
        runtime,
        SHARD,
        release="0.1.0rc2",
        batch=BATCH,
        adapter=adapter_identity(initial["manifest"]),
    )
    check(a["ready"]["fingerprint"] == ident == a["manifest"]["run_fingerprint"], "policy identity")
    check(
        a["ready"]["world"] == 2
        and a["ready"]["step"] == 0
        and a["ready"]["prefix_sharing"]
        and a["ready"]["trainable"] == 460800
        and a["ready"]["backend"] == "gloo",
        "native settings",
    )
    steps = a["steps"]
    check(
        [r["step"] for r in steps] == list(range(1, batches + 1))
        and [r["step"] for r in steps if r["committed"]] == list(range(4, batches + 1, 4)),
        "native updates",
    )
    for e in steps:
        check(
            e["world"] == 2
            and e["attempt"] == 0
            and e["sequence_count"] == 16
            and 16 <= e["tokens"] <= 64
            and math.isfinite(e["loss"])
            and e["cursor"]
            == dict(epoch=(e["step"] - 1) // STEPS, position=((e["step"] - 1) % STEPS + 1) * BATCH),
            "native actions",
        )
    check(
        a["done"]["step"] == a["manifest"]["step"] == batches
        and a["done"]["resumed_from"] == 0
        and a["done"]["samples"] == epochs * PROMPTS
        and a["done"]["tokens"] == sum(e["tokens"] for e in steps)
        and a["manifest"]["files"]["adapter_model.safetensors"]["sha256"] == a["adapter_sha256"],
        "native export",
    )
    for row in (a, b):
        check(
            row["evaluation"]["checked_generations"] == 160 and 0 < row["seconds"] < math.inf,
            "grade or time",
        )
        check(row["adapter_sha256"] != initial["adapter_sha256"], "unchanged export")
        check_scores(row["evaluation"], 160, "online policy")
    return dict(
        seed=seed,
        times=[a["seconds"], b["seconds"]],
        tokens=[a["done"]["tokens"], sum(sum(t["lengths"]) for r in ranks for t in r["trace"])],
        exact=[v["evaluation"]["exact_with_eos"] for v in (a, b)],
    )


def summarize(data):
    check(
        data["minimum_final_exact"] == TARGET
        and data["settings"] == SETTINGS
        and data["input_sha256"] == SHARD,
        "settings",
    )
    check([t["seed"] for t in data["trials"]] == list(SEEDS), "all seeds required")
    rows = []
    for i, t in enumerate(data["trials"]):
        check(t["order"] == list(ARMS[:: 1 if i % 2 == 0 else -1]), "launch order")
        rows.append(check_pair(t, data["parent"], data["sources"][0]))
    eligible = all(min(r["exact"]) >= TARGET for r in rows)
    rates = [r["times"][1] / r["times"][0] for r in rows] if eligible else []
    return dict(
        rows=rows,
        minimum=TARGET,
        paired=rates,
        median=median(rates) if rates else None,
        initial=data["parent"]["evaluation"]["exact_with_eos"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--banking77", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--launcher", type=Path, default=Path("bin/hematrain"))
    p.add_argument("--checkout", type=Path, default=Path("/mnt/shared"))
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--sft-steps", type=int, choices=tuple(PARENTS), default=144)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    p.add_argument("--peers", nargs=2, help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, help=argparse.SUPPRESS)
    p.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    p.add_argument("--supervised", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker and args.supervised and args.report == Path("-"):
        worker(args)
        return
    if not all((args.lab, args.model, args.banking77)) or args.report == Path("-"):
        p.error("provide --lab, local --model, --banking77 and an unused --report path")
    if os.path.lexists(args.report) or not args.report.parent.is_dir():
        p.error("choose a fresh output in an existing directory")
    data = launch(args)
    print(summarize(data))
    write_new(args.report, data)


if __name__ == "__main__":
    main()

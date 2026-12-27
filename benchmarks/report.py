"""Validate the checked-in evidence and render the offline, interactive report."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

from . import banking
from .compare import ATOL, RTOL, paired_rates, validate_pair
from .fleet import launch_ratios
from .pretrained import DIGESTS, MODEL, REVISION
from .rollout import GENERATIONS, LENGTH, MAX_LOG_GAP, MAX_TV, MODES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
REPORT = ROOT / "docs/evidence.html"
BANK_TRAIN_HASH = "047af85cb2614eccf4f938156e06d4928b916de2c69ace4c54ee8e0fcc167234"
BANK_RL_HASH = "4bffd5adf45d94e7748bb54ea2e42ec5ced9677ce9d35a6858e8d32b7138740c"
BANK_TEST_HASH = "a0bed34f8e98d233e914c8fc00feb1cdf4b21136d5f214df0f37df5d209dda46"
BANK_TRAIN = dict(name="PolyAI/BANKING77", revision=banking.REVISION, rows=192, sha256=BANK_TRAIN_HASH)
BANK_RL = dict(BANK_TRAIN, rows=32, sha256=BANK_RL_HASH)


def require(valid, receipt):
    if not valid:
        raise ValueError(f"inconsistent benchmark receipt: {receipt}")


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def check_medians(rows, metrics, name):
    for field, value in metrics.items():
        require(value == median(r[field] for r in rows), f"{name}/{field}")


def throughput(name, workers, count, *, baseline="trl", public=False, batch=4, policy=False):
    data = read(name)
    env = data["environment"]
    require(env["device"] == "cpu" and env["workers"] == workers and env["threads"] == 1, name)
    require(env["model"] == (MODEL if workers == 2 else "tiny"), name)
    runs = data["runs"]
    differences = []
    for i, (a, b) in enumerate(zip(runs["hematrain"], runs[baseline], strict=True), 1):
        validate_pair(a, b, i, baseline=baseline)
        differences.extend(abs(x - y) for x, y in zip(a["losses"], b["losses"], strict=True))
        if baseline != "trl" or public:
            differences.extend(
                abs(x - y) for x, y in zip(a["warmup_losses"], b["warmup_losses"], strict=True)
            )
        if baseline == "deepspeed":
            require(env["versions"]["deepspeed"] == "0.20.4", name)
            require(
                (b["zero_stage"], b["partitions"], b["updates"], b["skipped_steps"]) == (2, [2], 48, 0),
                name,
            )
        if baseline == "trl-shared":
            require(env["versions"]["trl"] == "1.20.0", name)
            require(b["loss_implementation"] == "hematrain" and b["updates"] == 48, name)
    result = {"max_gap": max(differences), "count": count}
    warmup = 8 if workers == 2 else 12
    steps = 40 if baseline != "trl" or public else 8 if workers == 2 else 100
    if public:
        warmup, steps = (2, 6) if policy else (32 // batch, 160 // batch)
    for kind in ("hematrain", baseline):
        rows = runs[kind]
        require(len(rows) == count, name)
        check_medians(rows, data["median"][kind], name)
        for row in rows:
            require(row["steps"] == steps and row["warmup"] == warmup, name)
            if public:
                require(row["global_batch"] == batch and row["samples"] == batch * steps, name)
                require(row["samples_per_second"] == row["samples"] / row["seconds"], name)
                require(len(row["warmup_losses"]) == warmup and row["peak_cuda_bytes"] == 0, name)
            if policy:
                trace = row["rollout_trace"]
                require(row["policy_updates"] == 2 and row["completions"] == 96, name)
                require(len(trace) == 8 and sum(t[0] for t in trace[2:]) == row["tokens"], name)
                for tokens, reward, ties in trace:
                    require(16 <= tokens <= 64 and 0 <= reward <= 1 and 0 <= ties <= 1, name)
            else:
                require(row["tokens"] == (steps * batch * 2 if workers == 2 else 26400), name)
            require(math.isfinite(row["seconds"]) and row["seconds"] > 0, name)
            require(row["tokens_per_second"] == row["tokens"] / row["seconds"], name)
            require(row["losses"][-1] == row["final_loss"], name)
        result[kind] = {"trials": [x["tokens_per_second"] for x in rows], **data["median"][kind]}
    return result


def rejected_pair(entry, baseline, name):
    require(entry["accepted"] is False and entry["dataset"] == BANK_TRAIN, name)
    require(
        entry["work"] == dict(warmup=8, steps=40, global_batch=4, samples=160, tokens=320),
        name,
    )
    require((entry["rtol"], entry["atol"]) == (RTOL, ATOL), name)
    require(not any("second" in k for k in entry), name)
    a, b = (entry[k + "_warmup"] + entry[k] for k in ("hematrain", baseline))
    require(len(a) == len(b) == 48, name)
    pairs = list(zip(a, b, strict=True))
    bad = [i for i, (x, y) in enumerate(pairs, 1) if not math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL)]
    gap = max(abs(x - y) for x, y in pairs)
    require(
        bad and bad == entry["mismatched_steps"] and entry["max_abs_loss_difference"] == gap,
        name,
    )
    return {"file": name, "gap": gap, "rejected": bad}


def public_throughput(*, rc2=False):
    cases = {k: k for k in ("torch", "deepspeed", "trl", "trl-shared")}
    if rc2:
        cases = {
            "sft-pytorch": "torch",
            "sft-rc1": "previous",
            "sft-b8-pytorch": "torch",
            "sft-b8-rc1": "previous",
            "grpo-rc1": "previous",
            "sft-zero": "deepspeed",
            "sft-trl": "trl",
            "sft-trl-ce": "trl-shared",
        }
    results = {}
    for key, baseline in cases.items():
        name = ("rc2/" if rc2 else "public-") + key
        rejected = name + "-rejected"
        have = [s for s in (name, rejected) if (RESULTS / (s + ".json")).is_file()]
        require(len(have) == 1, name)
        entry = read(have[0])
        policy, batch = key == "grpo-rc1", 8 if "-b8-" in key else 4
        if have[0] == rejected:
            require(not policy and batch == 4 and baseline == "trl", name)
            results[key] = rejected_pair(entry, baseline, rejected)
            continue
        env = entry["environment"]
        require(env["dataset"] == (BANK_RL if policy else BANK_TRAIN), name)
        result = throughput(name, 2, 6, baseline=baseline, public=True, batch=batch, policy=policy)
        pairs = paired_rates(entry["runs"], baseline)
        results[key] = {
            "file": name,
            "gap": result["max_gap"],
            "native": result["hematrain"]["tokens_per_second"],
            "reference": result[baseline]["tokens_per_second"],
            "wins": pairs["wins"],
        }
        if rc2:
            require(
                env["worker_version"] == "0.1.0rc2"
                and env["prefix_sharing"] is True
                and env["micro_batch"] == batch // 2
                and env["mode"] == ("grpo" if policy else "sft")
                and env["hardware"] == "Apple M4"
                and env["revision"] == REVISION
                and env["versions"]["torch"] == "2.16.0"
                and env["versions"]["transformers"] == "5.27.1"
                and env["versions"]["peft"] == "0.22.0",
                name,
            )
            workers = entry["runs"]["hematrain"]
            signature = workers[0]["worker"]
            require(
                signature["runtime"] == env["worker_version"]
                and signature["device"] == "cpu"
                and signature["backend"] == "gloo"
                and signature["dtype"] == "float32"
                and signature["world"] == 2
                and signature["global_batch"] == batch
                and signature["mode"] == env["mode"]
                and signature["trainable"] == 460800
                and signature["strategy"] == "ddp"
                and signature["gradient_compression"] == "none"
                and len(signature["workload"]) == 64,
                name,
            )
            for row in workers:
                require(row["worker"] == signature, name)
                checked_window(row, name, policy=policy, batch=batch)
            if baseline == "previous":
                require(env["previous_version"] == "0.1.0rc1", name)
                require(
                    all(r["timer"] == "rank_zero_after_reduction" for r in entry["runs"][baseline]), name
                )
            if policy:
                initial = next(r for r in read("rc2/banking") if r["seed"] == 42)
                require(env["initial_adapter_sha256"] == initial["ddp"]["adapter_sha256"], name)
                require(
                    env["generation"]
                    == dict(
                        generations=4,
                        max_new_tokens=4,
                        temperature=1.25,
                        policy_updates=2,
                        beta=0.02,
                        lr=0.00005,
                    ),
                    name,
                )
            require(pairs == entry["paired"], name)
            results[key].update(
                pairs,
                batch=batch,
                rates=[result[k]["trials"] for k in ("hematrain", baseline)],
                rss=[result[k]["peak_rss_bytes"] for k in ("hematrain", baseline)],
            )
    return results


def rollout():
    report = read("rollout")
    require(report["revision"] == REVISION and report["snapshot"] == MODEL, "rollout model")
    require(report["threads"] == 1 and report["device"] == "cpu", "rollout device")
    require(report["decode_steps"] == LENGTH and report["generations"] == GENERATIONS, "rollout budget")
    require(
        report["max_allowed_total_variation"] == MAX_TV
        and report["max_allowed_logp_gap"] == MAX_LOG_GAP,
        "rollout thresholds",
    )
    warmup, trials = report["warmup"], report["trials"]
    require(
        [tuple(t["order"]) for t in trials] == list(itertools.permutations(MODES)), "rollout ordering"
    )
    require([t["seed"] for t in [warmup, *trials]] == list(range(40, 47)), "rollout seeds")
    maximum = max(warmup[m]["max_total_variation"] for m in MODES)
    require(0 <= maximum <= MAX_TV, "rollout probabilities")
    rates = report["median_tokens_per_second"]
    for name in MODES:
        require(warmup[name]["distributions"] == warmup["valid_tokens"], "rollout distributions")
        for row in [warmup, *trials]:
            require(0 <= row[name]["max_logp_gap"] <= MAX_LOG_GAP, "rollout log probabilities")
            require(0 < row["valid_tokens"] <= LENGTH * GENERATIONS * 2, "rollout tokens")
        for row in trials:
            require(
                row[name]["tokens_per_second"] == row["valid_tokens"] / row[name]["seconds"] > 0,
                "rollout time",
            )
        require(rates[name] == median(r[name]["tokens_per_second"] for r in trials), "rollout median")
    return {"rates": rates, "max_tv": maximum, "lengths": report["prompt_tokens"]}


def check_lab_build(data, name):
    """Tie every Linux report to the worker tested under x86 emulation and the same ARM launcher."""
    wheel = "hematrain-0.1.0rc2-py3-none-any.whl"
    reference = read("rc2/linux-x64")
    require(
        reference["worker"] == wheel
        and data["worker_sha256"] == reference[wheel + "_sha256"]
        and data["launcher_sha256"] == read("rc2/linux-retention")["launcher_sha256"]
        and all(
            len(data[k]) == 64 and all(c in "0123456789abcdef" for c in data[k])
            for k in ("launcher_sha256", "worker_sha256")
        ),
        name,
    )


def network(name, *, limited, pretrained, candidate="diloco"):
    data = read(name)
    if name.startswith("rc2/"):
        check_lab_build(data, name)
    require(limited == bool(data.get("egress_discipline")), name)
    if limited:
        links = data["egress_discipline"]
        require(len(links) == 2 and all("5Mbit" in x and "20ms" in x for x in links), name)
    comm = data["communication"]
    settings = comm["settings"]
    require(settings["model"] == (MODEL if pretrained else "tiny"), name)
    require(
        settings["steps"] == 48 and settings["trials"] == 3 and settings["checkpoint_every"] == 16, name
    )
    if candidate == "diloco":
        require(settings["local_steps"] == 4, name)
    else:
        require(
            candidate in ("fp16", "int8", "int12") and settings["gradient_compression"] == candidate,
            name,
        )
    require(
        [r["strategy"] for r in comm["runs"]] == ["ddp", candidate, candidate, "ddp", "ddp", candidate],
        name,
    )
    pairs = {}
    for kind in ("ddp", candidate):
        rows = [r for r in comm["runs"] if r["strategy"] == kind]
        check_medians(rows, comm["median"][kind], name)
        require([r["trial"] for r in rows] == [1, 2, 3], name)
        for r in rows:
            require(r["tokens"] == (384 if pretrained else 576) and r["samples"] == 192, name)
            require(r["synchronizations"] == (12 if kind == "diloco" else 48), name)
            size = r["trainable_parameters"] * (2 if kind == "fp16" else 4)
            if kind in ("int8", "int12"):
                # All q/v adapters in this snapshot contain whole blocks.
                require(pretrained and r["trainable_parameters"] == 460800, name)
                size = 460800 * int(kind[3:]) // 8 + 4 * 1800
            require(r["logical_tensor_bytes_per_participant"] == size * r["synchronizations"], name)
            require(r["tx_bytes"] == sum(item["tx"] for item in r["peer_interface_bytes"]), name)
            require(0 < r["training_seconds"] < r["elapsed_seconds"], name)
            require(
                len(r["checkpoint_times"]) == 3
                and sum(r["checkpoint_times"]) == r["checkpoint_seconds"],
                name,
            )
            require(r["evaluation_tokens"] == (48 if pretrained else 24), name)
            if pretrained:
                require(r["trainable_parameters"] == 460800 and 0 <= r["exact_with_eos"] <= 24, name)
        middle = comm["median"][kind].copy()
        if pretrained:
            middle["exact_with_eos"] = median(r["exact_with_eos"] for r in rows)
        pairs[kind] = [middle, *rows]
    return pairs


def check_scores(info, tickets, name):
    flags = info["outcomes"]
    require(info["tickets"] == len(flags) == tickets, name)
    require(all(x in (0, 1, 2) for x in flags), name)
    require(flags.count(2) == info["exact_with_eos"], name)
    require(sum(x > 0 for x in flags) == info["correct_code"], name)
    require(math.isfinite(info["target_nll"]) and info["target_nll"] >= 0, name)
    return [info["exact_with_eos"], info["target_nll"]]


def banking_scores(*, rc2=False):
    """Check all arms against the same data and optimizer budgets."""
    stages = ("ddp", "fp16", "diloco", "diloco_lower", "grpo", "grpo_diloco")
    runs = read("rc2/banking" if rc2 else "banking")
    if rc2:
        stages = ("ddp", "grpo", "shared", "grpo_shared", "int8", "grpo_int8", "int12", "grpo_int12")
        original = {r["seed"]: r for r in read("banking")}
    require(sorted(r["seed"] for r in runs) == [42, 43, 44], "BANKING77 seeds")
    points = {}
    for run in runs:
        seed = run["seed"]
        require((run["snapshot"], run["revision"]) == (MODEL, REVISION), "BANKING77 model")
        dataset = run["dataset"]
        require(
            dataset["name"] == "PolyAI/BANKING77" and dataset["revision"] == banking.REVISION, "dataset"
        )
        require(tuple(dataset["classes"]) == banking.CLASSES, "class order")
        require(tuple(dataset["split_sizes"]) == banking.SIZES, "split sizes")
        require(
            dataset["sha256"]
            == [
                BANK_TRAIN_HASH,
                BANK_RL_HASH,
                BANK_TEST_HASH,
            ],
            "fixed split contents",
        )
        require(run["base"] == runs[0]["base"] and run["base"]["checked_generations"] == 160, "base")
        scores = {"base": check_scores(run["base"], 160, "base scoring")}
        for name in stages:
            row = run[name]
            config = row["settings"]
            is_policy = name.startswith("grpo")
            local = "diloco" in name
            steps = 8 if is_policy else 144
            fixed = dict(
                mode="grpo" if is_policy else "sft",
                strategy="diloco" if local else "ddp",
                seed=seed,
                steps=steps,
                max_length=96,
                lr=0.00005 if is_policy else 0.0005,
                lora_rank=8,
                lora_alpha=16,
                targets=["q_proj", "v_proj"],
                async_checkpoint=True,
                checkpoint_every=4 if is_policy else 16,
            )
            if local:
                fixed.update(
                    local_steps=2 if is_policy else 4,
                    outer_momentum=0.9,
                    outer_lr=0.2 if name == "diloco_lower" else 0.7,
                )
            variant = name.removeprefix("grpo_")
            if variant in ("fp16", "int8", "int12"):
                fixed.update(gradient_compression=variant)
            if variant == "shared":
                fixed.update(prefix_sharing=True)
            if is_policy:
                fixed.update(
                    generations=4, temperature=1.25, policy_updates=2, max_new_tokens=4, beta=0.02
                )
                require(row["completions"] == 128 and 0 < row["nonconstant_reward_groups"] <= 32, name)
                parent = variant if rc2 and variant != "grpo" else "ddp"
                require(row["initial_adapter_sha256"] == run[parent]["adapter_sha256"], name)
            else:
                require(row["training"]["tokens"] == 1152, name)
            require(config == fixed and (row["global_batch"], row["micro_batch"]) == (4, 2), name)
            require(0 < row["nonzero_gradient_reports"] <= steps // config.get("local_steps", 1), name)
            require(row["trainable"] == 460800 and len(row["adapter_sha256"]) == 64, name)
            require(row["training"]["step"] == steps and row["training"]["samples"] == steps * 4, name)
            require(row["evaluation"]["checked_generations"] == 160, name)
            scores[name] = check_scores(row["evaluation"], 160, name)
        if rc2:
            for ordinary, shared in (("ddp", "shared"), ("grpo", "grpo_shared")):
                for key in ("adapter_sha256", "evaluation"):
                    require(run[ordinary][key] == original[seed][ordinary][key], "RC1 replay")
                before, after = (run[k]["evaluation"] for k in (ordinary, shared))
                require(before["outcomes"] == after["outcomes"], "shared evaluation")
                require(abs(before["target_nll"] - after["target_nll"]) < 0.00021, "shared NLL")
        points[seed] = scores
    return points


def quality():
    runs = read("pretrained")
    require(len(runs) == 6, "pretrained")
    points = {}
    for run in runs:
        seed = run["seed"]
        horizon = run["ddp"]["training"]["step"]
        require(run["revision"] == REVISION and run["snapshot"] == MODEL, "pretrained")
        scores = {}
        for name in ("base", "ddp", "diloco", "grpo", "grpo_diloco"):
            info = run[name]
            if name != "base":
                steps = 8 if name.startswith("grpo") else horizon
                require(
                    info["training"]["step"] == steps and info["training"]["samples"] == 4 * steps, name
                )
                require(info["trainable"] == 460800 and info["nonzero_gradient_reports"] > 0, name)
                info = info["evaluation"]
            scores[name] = check_scores(info, 24, name)
        points.setdefault(horizon, {})[seed] = scores
    require(set(points) == {48, 144} and all(set(p) == {42, 43, 44} for p in points.values()), "seeds")
    return points


def intervals():
    points = {}
    for run in read("pretrained") + read("windows") + read("rates"):
        value = run["diloco"]
        if value["training"]["step"] != 144:
            continue
        width = run.get("sft_window", 4)
        rate = run["outer_lr"] if "sft_window" in run else 0.7
        seed = run["seed"]
        require(run["revision"] == REVISION and run["snapshot"] == MODEL, "window model")
        require(
            value["training"]["samples"] == 576 and value["training"]["tokens"] == 1152, "window data"
        )
        require(
            value["trainable"] == 460800 and value["nonzero_gradient_reports"] == 144 // width, "windows"
        )
        info = value["evaluation"]
        check_scores(info, 24, "sweep")
        trial = (width, rate)
        require(seed not in points.setdefault(trial, {}), "duplicate trial")
        points[trial][seed] = info["exact_with_eos"]
    grid = [(2, 0.7), (2, 0.1), (4, 0.7), (4, 0.2), (8, 0.7), (8, 0.3)]
    require(set(points) == set(grid) and all(set(p) == {42, 43, 44} for p in points.values()), "grid")
    return [[width, rate, points[(width, rate)]] for width, rate in grid]


def compression():
    points = {}
    for run in read("compression"):
        seed = run["seed"]
        require(run["revision"] == REVISION and run["snapshot"] == MODEL, "compressed model")
        info = run["fp16"]
        step = info["training"]
        require(
            (step["step"], step["samples"], step["tokens"]) == (144, 576, 1152), "compressed workload"
        )
        require(
            info["trainable"] == 460800 and info["nonzero_gradient_reports"] == 144,
            "compressed gradients",
        )
        result = info["evaluation"]
        check_scores(result, 24, "compressed scores")
        require(seed not in points, "duplicate compression trial")
        points[seed] = result["exact_with_eos"]
    require(set(points) == {42, 43, 44}, "compressed seeds")
    return {
        "quality": points,
        "network": network("smollm2-fp16", pretrained=True, limited=True, candidate="fp16"),
    }


def objectives(*, public=False):
    rejected = read("public-trl-rejected" if public else "cpu-ddp-rejected")
    audit = read("public-objectives" if public else "objectives")
    if public:
        require(audit["dataset"] == rejected["dataset"], "objective replay data")
    require(rejected["accepted"] is False and audit["revision"] == REVISION, "objectives")
    require((rejected["rtol"], rejected["atol"]) == (RTOL, ATOL), "tolerance")
    rows = audit["rows"]
    require([r["step"] for r in rows] == list(range(1, 49)), "objective steps")
    start = 0 if "trl_warmup" in rejected else 8
    for kind in ("trl", "hematrain"):
        trace = rejected.get(kind + "_warmup", []) + rejected[kind]
        require([r[kind] for r in rows[start:]] == trace, f"objective replay {kind}")
    bad = [
        r["step"]
        for r in rows[start:]
        if not math.isclose(r["hematrain"], r["trl"], abs_tol=ATOL, rel_tol=RTOL)
    ]
    require(bad and bad == rejected["mismatched_steps"], "rejected timings")
    gap = max(abs(r["hematrain"] - r["trl"]) for r in rows[start:])
    require(gap == rejected["max_abs_loss_difference"], "rejected loss")
    return {
        "gap": gap,
        "mismatches": bad,
        "fixed": max(abs(r["hematrain"] - r["trl_at_hematrain_weights"]) for r in rows),
    }


def recovery():
    vm = read("linux-vm")
    require(vm["incoherent_mount"]["blocked_before_training"], "lock test")
    require(vm["recovered_step"] >= vm["durable_step_at_loss"] and vm["recovered_world"] == 1, "VM")
    events = vm["grpo"]["events"]
    require([e["world"] for e in events if e["event"] == "ready"] == [2, 1], "VM shrink")
    require(any(e.get("reason") == "replica_layout_changed" for e in events), "VM optimizer")
    require(vm["verify_policy"]["events"][-1].get("resumed") and events[-1]["step"] == 32, "VM export")
    require(
        vm["completions"] == 1024 and vm["nonzero_windows"] == vm["policy_windows"] == 16, "VM rollouts"
    )
    result = {
        k: vm[k] for k in ("restart_seconds", "recovered_step", "observed_step_at_loss", "completions")
    }
    drills = []
    for name, strategy, phase, world in (
        ("linux-wheel", "fsdp", "sft", 1),
        ("linux-hsdp", "hsdp", "sft", 4),
        ("linux-diloco", "diloco", "grpo", 4),
    ):
        job = read(name)
        require(
            (job["strategy"], job["loss_phase"], job["recovered_world"]) == (strategy, phase, world),
            name,
        )
        require(job["recovered_step"] >= job["durable_step_at_loss"] > 0, name)
        require(job["grpo_nonzero_reports"] > 0 and job["grpo"]["events"][-1]["step"] == 12, name)
        drills.append(
            [name, strategy, phase, job["workers_per_host"] * 2, world, job["restart_seconds"]]
        )
    replays = []
    for name in ("ddp", "fp16", "fsdp", "hsdp", "diloco", "grpo", "fp16-grpo", "diloco-grpo"):
        proof = read("replay-" + name)
        require(proof["signal"] == "SIGKILL" and proof["final_step"] == 12, name)
        require(proof["gradient_compression"] == ("fp16" if name.startswith("fp16") else "none"), name)
        require(proof["mode"] == ("grpo" if name.endswith("grpo") else "sft"), name)
        require(
            set(proof["exact_match"])
            == {"adapter", "optimizer", "rng", "data_cursor", "export", "losses"},
            name,
        )
        replays.append(
            [
                name,
                "fp16" if name.startswith("fp16") else proof["strategy"],
                proof["mode"],
                proof["world"],
                proof["restart_seconds"],
            ]
        )
    control = read("linux-controller")
    require(control["lost_role"] == "controller" and control["relaunch"] == "explicit", "controller")
    require(control["idle_peers_with_free_lock"] == 2, "controller peers")
    require(0 < control["idle_seconds"] < control["restart_seconds"], "controller timing")
    states = control["sft"]["events"]
    require(
        [e["step"] for e in states if e["event"] == "ready"] == [0, control["recovered_step"]],
        "controller resume",
    )
    require(
        control["recovered_step"] >= control["durable_step_at_loss"] > 0
        and control["recovered_world"] == 2,
        "controller layout",
    )
    require(
        states[-1]["step"] == 24
        and control["grpo_nonzero_reports"] == control["grpo_total_reports"] == 12,
        "controller finish",
    )
    return {
        "vm": result,
        "drills": drills,
        "replays": replays,
        "controller": {k: control[k] for k in ("idle_seconds", "restart_seconds", "recovered_step")},
    }


def parity(prefix=""):
    proof = read(prefix + "parity")
    require(proof["passed"] and set(proof["comparisons"]) == {"ddp2", "fsdp2", "hsdp4"}, "parity")
    values = {}
    for kind, group in proof["comparisons"].items():
        steps = group["steps"]
        require(
            len(steps) == 6 and all(s["passed"] and s["same_tokens_and_cursor"] for s in steps), kind
        )
        values[kind] = max(s["max_adapter_abs_diff"] for s in steps)
    for name in ("diloco-parity", "grpo-diloco-parity"):
        proof = read(prefix + name)
        require(proof["passed"] and [x["step"] for x in proof["checkpoints"]] == [2, 4, 6], name)
        values[name] = max(s["max_adapter_abs_diff"] for s in proof["checkpoints"])
    proof = read(prefix + "resize")
    require(proof["passed"], "resize")
    for name, starting in (("ddp2", 2), ("fsdp2", 2), ("hsdp4", 4)):
        layout = proof["placements"][name]
        require([s["world"] for s in layout] == [starting, starting // 2, starting], name)
        require([s["resumed_from"] for s in layout] == [0, 2, 4], name)
        require(all(s["world"] * s["accumulate"] == 4 for s in layout), name)
        rows = proof["comparisons"][name]["steps"]
        require(len(rows) == 6 and all(s["passed"] and s["same_tokens_and_cursor"] for s in rows), name)
        values["resize-" + name] = max(s["max_adapter_abs_diff"] for s in rows)
    return values


def indexing():
    result = read("index")
    size, count, trials = result["bytes"], result["rows"], result["trials"]
    require(count == 524288 and result["shards"] == 4 and trials == 6, "index corpus")
    require(result["compared_boundaries_per_index"] == count + 4, "boundaries")
    rates = result["median_mib_per_second"]
    for engine in ("blood", "python"):
        times = result["seconds"][engine]
        require(len(times) == trials and min(times) > 0, "index timings")
        require(median(size / (1024**2 * t) for t in times) == rates[engine], "index medians")
    return {"rows": count, "mib": size / 1024**2, **rates}


def checked_window(row, name, *, policy, batch=4, warmup=None, steps=None):
    if warmup is None:
        warmup, steps = (2, 6) if policy else (32 // batch, 160 // batch)
    require(
        (row["global_batch"], row["warmup"], row["steps"], row["samples"])
        == (batch, warmup, steps, steps * batch)
        and row["timer"] == "synchronized_rank_max"
        and 0 < row["seconds"] < math.inf
        and row["tokens_per_second"] == row["tokens"] / row["seconds"]
        and row["samples_per_second"] == row["samples"] / row["seconds"]
        and row["peak_rss_bytes"] > 0
        and row["peak_cuda_bytes"] == 0
        and row["final_loss"] == row["losses"][-1],
        name,
    )
    if policy:
        digest = row["action_sha256"]
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), name)
        trace = row["rollout_trace"]
        require(
            row["policy_updates"] == 2
            and row["completions"] == steps * batch * 4
            and len(trace) == steps + warmup
            and sum(t[0] for t in trace[warmup:]) == row["tokens"],
            name,
        )
    else:
        require(row["tokens"] == 2 * steps * batch, name)


def paired_switch(
    entry, *, mode, name, switch="prefix_sharing", pairs=6, hosts=2, warmup=None, steps=None
):
    env = entry["environment"]
    strategy = "fsdp" if switch == "retain_rollout_weights" else "ddp"
    scaling = switch == "scale_out"
    require(
        entry["switch"] == switch
        and entry["hosts"] == hosts
        and entry["micro_batch"] == 2
        and env["runtime"] == "0.1.0rc2"
        and (("world" not in env) if scaling else env["world"] == 2)
        and env["global_batch"] == 4
        and env["device"] == "cpu"
        and env["backend"] == "gloo"
        and env["strategy"] == strategy
        and env["dtype"] == "float32"
        and env["mode"] == mode
        and env["gradient_compression"] == "none"
        and env["trainable"] == 460800
        and len(env["workload"]) == 64,
        name,
    )
    runs = entry["runs"]
    require(len(runs["hematrain"]) == pairs, name)
    for i, (a, b) in enumerate(zip(runs["hematrain"], runs["standard"], strict=True), 1):
        validate_pair(a, b, i, baseline="standard")
        for world, r in ((2, a), (1, b)):
            checked_window(r, name, policy=mode == "grpo", warmup=warmup, steps=steps)
            if scaling or name == "rc2/linux-prefix":
                expect = name.endswith("-shared") if scaling else world == 2
                require(r["prefix_sharing"] is expect and r["retain_rollout_weights"] is False, name)
            if scaling:
                require(
                    r["world"] == world
                    and r["accumulate"] * world == 2
                    and r["seconds"] < r["launch_seconds"] < math.inf,
                    name,
                )
    matched = paired_rates(runs, "standard")
    require(matched == entry["paired"], name)
    rates = [[r["tokens_per_second"] for r in runs[arm]] for arm in ("hematrain", "standard")]
    gap = max(
        abs(x - y)
        for a, b in zip(runs["hematrain"], runs["standard"], strict=True)
        for field in ("warmup_losses", "losses")
        for x, y in zip(a[field], b[field], strict=True)
    )
    result = {
        "file": name,
        "gap": gap,
        "rates": rates,
        "native": median(rates[0]),
        "reference": median(rates[1]),
        "rss": [median(r["peak_rss_bytes"] for r in runs[arm]) for arm in ("hematrain", "standard")],
        **matched,
    }
    if scaling or name == "rc2/linux-prefix":
        times = launch_ratios(runs)
        require(
            entry["launch_ratio"] == median(times)
            and all(r["seconds"] < r["launch_seconds"] < math.inf for arm in runs.values() for r in arm),
            name,
        )
        result.update(launch_ratio=median(times), wall_ratios=times)
    if scaling:
        require(
            entry["prefix_sharing"] == name.endswith("-shared")
            and entry["reference_hosts"] == 1
            and entry["parallel_efficiency"] == matched["median"] / 2,
            name,
        )
        result["parallel_efficiency"] = entry["parallel_efficiency"]
    return result


def linux_prefix():
    name = "rc2/linux-prefix"
    raw = read(name)
    check_lab_build(raw, name)
    entry = raw["prefix"]
    require(
        raw["worker"] == "hematrain-0.1.0rc2-py3-none-any.whl"
        and "egress_discipline" not in raw
        and (entry["snapshot"], entry["revision"]) == (MODEL, REVISION)
        and (entry["dataset"], entry["dataset_revision"]) == (BANK_TRAIN["name"], banking.REVISION)
        and entry["sha256"] == [BANK_TRAIN_HASH, BANK_RL_HASH]
        and entry["initial_sft_steps"] == 144
        and entry["initial_sft_seed"] == 42,
        name,
    )
    return {mode: paired_switch(entry[mode], mode=mode, name=name) for mode in ("sft", "grpo")}


def crossover(batch, reference="torch", *, guests=False):
    prefix = "vm-" if guests else ""
    name = f"rc2/{prefix}{'sharing' if reference == 'standard' else 'crossover'}-{batch}"
    raw = read(name)
    env = raw["environment"]
    require(
        (env["model"], env["revision"]) == (MODEL, REVISION)
        and env["seed"] == 42
        and env["workers"] == 2
        and env["threads"] == 1
        and env["device"] == "cpu"
        and env["runtime"] == "0.1.0rc2"
        and env["global_batch"] == batch
        and env["dataset"] == BANK_TRAIN,
        name,
    )
    runs = raw["runs"]
    require(len(runs["hematrain"]) == 6, name)
    for i, (a, b) in enumerate(zip(runs["hematrain"], runs[reference], strict=True), 1):
        validate_pair(a, b, i, baseline=reference)
        for r in (a, b):
            require(
                r["global_batch"] == batch
                and r["tokens"] == 320
                and r["samples"] == 160
                and r["warmup"] == 32 // batch
                and r["steps"] == len(r["step_seconds"]) == 160 // batch
                and all(0 < t < math.inf for t in r["step_seconds"])
                and sum(r["step_seconds"]) == r["seconds"]
                and r["tokens_per_second"] == 320 / r["seconds"],
                name,
            )
    pairs = paired_rates(runs, reference)
    require(pairs == raw["paired"], name)
    sizes = raw["positions"]
    require(0 < sizes["shared"] < sizes["rows"] and 0 < sizes["packed_batches"] <= 320 // batch, name)
    result = dict(file=name, **sizes, **pairs)
    if guests:
        from .crossover import check_peer_digests

        require(
            env["dtype"] == "float32"
            and env["accelerator"] is None
            and len(env["settings_sha256"]) == 64
            and len(env["worker_source_sha256"]) == 64,
            name,
        )

        check_peer_digests(env["boot_digests"])
        checks = raw["adapter_checks"]
        require(
            env["hosts"] == 2
            and env["boot_digests"] == read("rc2/vm-loss")["boot_digests"]
            and env["backend"] == "gloo"
            and env["platform"].startswith("Linux-")
            and len(checks) == 6
            and all(
                c["elements"] == 460800
                and 0 <= c["relative_l2"] <= 1e-3
                and 0 <= c["max_abs"] < math.inf
                for c in checks
            )
            and sizes == read(f"rc2/crossover-{batch}")["positions"],
            name,
        )
        result["max_relative_l2"] = max(c["relative_l2"] for c in checks)
    return result


def long_prompt():
    from .branch import verify

    receipt = read("rc2/branch")
    verify(receipt)
    initial = next(r for r in read("rc2/banking") if r["seed"] == 42)
    require(receipt["initial_adapter_sha256"] == initial["ddp"]["adapter_sha256"], "branch adapter")
    return [
        [
            r["prompt_tokens"],
            r["valid_tokens"],
            r["paired_median"],
            max(t["relative_gradient_error"] for t in r["trials"]),
        ]
        for r in receipt["runs"]
    ]


def release_replays():
    cases = {
        "ddp": ("ddp", "none"),
        "fp16": ("ddp", "fp16"),
        "fsdp": ("fsdp", "none"),
        "hsdp": ("hsdp", "none"),
        "diloco": ("diloco", "none"),
        "grpo": ("ddp", "none"),
        "fp16-grpo": ("ddp", "fp16"),
        "diloco-grpo": ("diloco", "none"),
        "int12": ("ddp", "int12"),
        "int8-grpo": ("ddp", "int8"),
        "fsdp-grpo": ("fsdp", "none"),
    }
    results = []
    for key, (strategy, codec) in cases.items():
        name = "rc2/replay-" + key
        r = read(name)
        phase = "grpo" if key.endswith("grpo") else "sft"
        require(
            r["strategy"] == strategy
            and r["gradient_compression"] == codec
            and r["mode"] == phase
            and r["prefix_sharing"] == (key in ("int12", "int8-grpo", "fsdp-grpo"))
            and r["retain_rollout_weights"] == (key == "fsdp-grpo")
            and r["world"] == (4 if strategy == "hsdp" else 2)
            and r["signal"] == "SIGKILL"
            and 4 < r["after_step"] < 12
            and r["resumed_step"] == 4
            and r["final_step"] == 12
            and r["adapter_tensors"] > 0
            and len(r["losses"]) == (6 if strategy == "diloco" else 12)
            and all(math.isfinite(x) for x in r["losses"])
            and r["restart_seconds"] > 0
            and set(r["exact_match"])
            == {"adapter", "optimizer", "rng", "data_cursor", "export", "losses"},
            name,
        )
        if r["prefix_sharing"]:
            require(r["async_checkpoint"], name)
        if key == "fsdp-grpo":
            require(r["max_new_tokens"] == 4, name)
        results.append(
            [name, strategy, phase, codec, r["prefix_sharing"], r["world"], r["restart_seconds"]]
        )
    return results


def workflow(batch_size):
    from .pipeline import ARMS, validate

    name = "rc2/batched" if batch_size == 16 else "rc2/pipeline"
    data = read(name)
    require(data.get("eval_batch_size", 1) == batch_size, name)
    grades = read("rc2/banking")
    ratios = validate(data, grades)
    require(data["paired"] == ratios, name)
    trials, nll_gaps = [], []
    for pair in data["pairs"]:
        reference = next(r for r in grades if r["seed"] == pair["seed"])
        stages = []
        for arm in ("current", "previous"):
            r = pair[arm]
            for label, stage in zip(("sft", "grpo"), ARMS[arm], strict=True):
                nll_gaps.append(abs(r[label]["nll"] - reference[stage]["evaluation"]["target_nll"]))
            stages.extend([r["sft"]["launch_seconds"] + r["grpo"]["launch_seconds"], r["wall_seconds"]])
        trials.append([pair["seed"], pair["order"][0], *stages])
    return {"file": name, "trials": trials, "nll_gap": max(nll_gaps), **ratios}


def check_linux_x64():
    name = "rc2/linux-x64"
    record = read(name)
    sft, policy, reopened = record["jobs"]
    probes = record["collectives"]
    require(
        record["pip_check"] is True
        and record["launcher"] == "0.1.0-rc.2"
        and record["torch"].startswith("2.16.0")
        and "x86-64" in record["environment"]
        and len(probes) == 4
        and {(r["collective"], r["bytes_per_input"]) for r in probes}
        == set(itertools.product(("all_reduce", "all_gather"), (4, 1 << 20)))
        and all((r["world"], r["backend"], r["trials"]) == (2, "gloo", 6) for r in probes)
        and all((r["indexer"], r["strategy"], r["world"]) == ("blood", "ddp", 2) for r in record["jobs"])
        and reopened["resumed"]
        and reopened["initial"] == reopened["step"] == 12
        and reopened["mode"] == "grpo"
        and reopened["adapter"] == policy["adapter"]
        and policy["completions"] == 384,
        name,
    )
    for row, mode, count, tokens in ((sft, "sft", 24, 192), (policy, "grpo", 12, 384)):
        require(
            row["initial"] == 0
            and row["step"] == count == len(row["losses"])
            and row["mode"] == mode
            and row["samples"] == count * 4
            and row["adapter"] == f"adapter-{count:012d}"
            and row["valid_tokens"] == tokens
            and 0 < row["nonzero_gradients"] <= count
            and all(math.isfinite(x) for x in row["losses"]),
            name,
        )


def check_drill_trajectory(raw, phase, name):
    """Replay event order. A restart rolls back all steps beyond its recovered cursor."""
    events = raw[phase]["events"]
    last = 24 if phase == "sft" else 12
    interrupted = raw["loss_phase"] == phase
    starts = [i for i, r in enumerate(events) if r["event"] == "ready"]
    require(starts and starts[0] == 0 and len(starts) == 1 + interrupted, name)
    committed = []
    for i, start in enumerate(starts):
        ready = events[start]
        step = ready["step"]
        end = starts[i + 1] if i + 1 < len(starts) else len(events)
        batch = [e for e in events[start:end] if e["event"] == "step"]
        require(
            ready["mode"] == phase
            and ready["global_batch"] == 4
            and step == (raw["recovered_step"] if i else 0)
            and ready["cursor"]
            == (
                committed[step - 1]["cursor"]
                if step and step <= len(committed)
                else {"epoch": 0, "position": 0}
            )
            and [e["step"] for e in batch] == list(range(step + 1, step + len(batch) + 1))
            and all(e["world"] == ready["world"] for e in batch),
            name,
        )
        if interrupted and i == 0:
            observed = raw["observed_step_at_loss"]
            require(
                0 < observed <= len(batch)
                and batch[observed - 1]["durable_step"] == raw["durable_step_at_loss"],
                name,
            )
        committed[step:] = batch
    final = events[-1]
    require(
        final["event"] == "done"
        and final["step"] == len(committed) == last
        and final["samples"] == len(batch) * 4
        and final["tokens"] == sum(e["tokens"] for e in batch)
        and [e["step"] for e in committed] == list(range(1, last + 1))
        and all(
            e["cursor"] == {"epoch": j // 8, "position": (j % 8 + 1) * 4}
            and math.isfinite(e["loss"])
            and math.isfinite(e["grad_norm"])
            for j, e in enumerate(committed)
        ),
        name,
    )
    if phase == "grpo":
        limit = 32 if raw["loss_phase"] == "sft" else 128
        require(
            all(e["sequence_count"] == 32 and 32 <= e["tokens"] <= limit for e in committed)
            and raw["grpo_nonzero_reports"] == sum(e["grad_norm"] > 0 for e in committed)
            and raw["grpo_total_reports"] == len(committed),
            name,
        )
    else:
        require(all(e["tokens"] == 8 for e in committed), name)


def release_drills():
    """Interrupted jobs running the packaged worker in isolated Linux guests."""
    check_linux_x64()
    receipts = []
    for label, strategy, phase, initial, recovered in (
        ("retention", "fsdp", "grpo", 2, 1),
        ("hybrid", "hsdp", "grpo", 4, 4),
        ("controller", "ddp", "sft", 2, 2),
    ):
        name = "rc2/linux-" + label
        raw = read(name)
        check_lab_build(raw, name)
        for mode in ("sft", "grpo"):
            check_drill_trajectory(raw, mode, name)
        events = raw[phase]["events"]
        ready = [e for e in events if e["event"] == "ready"]
        require(
            raw["worker"] == "hematrain-0.1.0rc2-py3-none-any.whl"
            and raw["async_checkpoint"]
            and raw["strategy"] == strategy
            and raw["loss_phase"] == phase
            and raw["spare"] == (label == "hybrid")
            and raw["recovered_world"] == recovered
            and 0 < raw["restart_seconds"] < raw[phase]["elapsed_seconds"]
            and 4 <= raw["durable_step_at_loss"] <= raw["observed_step_at_loss"] < events[-1]["step"]
            and raw["durable_step_at_loss"] <= raw["recovered_step"] < events[-1]["step"]
            and [e["world"] for e in ready] == [initial, recovered]
            and [e["step"] for e in ready] == [0, raw["recovered_step"]]
            and ready[0]["fingerprint"] == ready[1]["fingerprint"]
            and all(
                e["runtime"] == "0.1.0rc2"
                and e["prefix_sharing"]
                and e["retain_rollout_weights"] == (phase == "grpo")
                and e["indexer"] == "blood"
                for e in ready
            )
            and raw["sft"]["events"][-1]["step"] == 24
            and raw["grpo"]["events"][-1]["step"] == 12
            and 0 < raw["grpo_nonzero_reports"] <= raw["grpo_total_reports"] == 12,
            name,
        )
        if label == "controller":
            require(
                raw["lost_role"] == "controller"
                and raw["relaunch"] == "explicit"
                and raw["idle_peers_with_free_lock"] == 2
                and 0 < raw["idle_seconds"] < raw["restart_seconds"],
                name,
            )
        receipts.append(
            [name, strategy, phase, initial, recovered, raw["recovered_step"], raw["restart_seconds"]]
        )
    return receipts


def shard_control(*, budgeted=False):
    name = "rc2/budgeted" if budgeted else "rc2/sharded"
    raw = read(name)
    summary = paired_switch(
        raw,
        name=name,
        mode="grpo",
        switch="retain_rollout_weights",
        pairs=4,
        hosts=1,
        warmup=2,
        steps=6,
    )
    runs = raw["runs"]
    all_runs = runs["hematrain"] + runs["standard"]
    reference = read("rc2/sharded")
    require(
        raw["environment"] == reference["environment"]
        and all(
            r["tokens"] == 198
            and r["completions"] == 96
            and r["action_sha256"] == reference["runs"]["standard"][0]["action_sha256"]
            for r in all_runs
        ),
        name,
    )
    if budgeted:
        plan = runs["hematrain"][0]
        retained = plan["retained_weight_bytes"]
        kept, total = plan["retained_units"], plan["sharded_units"]
        times = launch_ratios(runs)
        require(
            0 < retained <= (256 << 20)
            and 0 < kept < total
            and all(
                r["prefix_sharing"] is True and r["seconds"] < r["launch_seconds"] < math.inf
                for r in all_runs
            )
            and all(
                r["retain_rollout_weights"] is True
                and r["rollout_weight_budget_mib"] == 256
                and r["retained_units"] == kept
                and r["sharded_units"] == total
                and r["retained_weight_bytes"] == retained
                for r in runs["hematrain"]
            )
            and all(
                r["retain_rollout_weights"] is False and r.get("rollout_weight_budget_mib", 0) == 0
                for r in runs["standard"]
            )
            and raw["launch_ratio"] == median(times),
            name,
        )
        summary.update(retained=retained, kept=kept, total=total, launch=median(times))
    return summary


def rollout_control(kind):
    name = "rc2/" + kind
    raw = read(name)
    summary = paired_switch(
        raw,
        name=name,
        mode="grpo",
        pairs=4,
        hosts=1,
        warmup=1,
        steps=3,
    )
    measured = [trial for runs in raw["runs"].values() for trial in runs]
    tokens = 96 if kind == "long" else 1840
    require(
        len({r["action_sha256"] for r in measured}) == 1
        and all(r["tokens"] == tokens and r["completions"] == 48 for r in measured),
        name,
    )
    if kind == "sums":
        require(
            all(sum(4 * (1 - r[2]) for r in trial["rollout_trace"][1:]) == 9 for trial in measured), name
        )
    return {**summary, "tokens": tokens}


def release_guests():
    """Check the separate-kernel run, counting replayed GRPO batches only once."""
    name = "rc2/vm-loss"
    raw = read(name)
    check_lab_build(raw, name)
    return check_guest_run(raw)


def check_guest_run(raw):
    from .crossover import check_peer_digests

    name = "rc2/vm-loss"
    sft, policy, outage = raw["sft"], raw["grpo"], raw["outage"]
    ids = raw["boot_digests"]
    check_peer_digests(ids)
    expected_files = {
        **{"/opt/ht/model/" + k: v for k, v in DIGESTS.items()},
        "/opt/ht/sft/train.jsonl": BANK_TRAIN_HASH,
        "/opt/ht/grpo/train.jsonl": BANK_RL_HASH,
        "/usr/local/bin/hematrain": raw["launcher_sha256"],
    }
    require(
        raw["split_sha256"] == [BANK_TRAIN_HASH, BANK_RL_HASH, BANK_TEST_HASH]
        and raw["outage_boots"] == [[ids[0]], [ids[1], ids[1]]]
        and [w["inputs"] for w in raw["scale_witness"]] == [expected_files] * 2
        and [w["boot"] for w in raw["scale_witness"]] == ids,
        name,
    )
    # Reconstruct the base identity from the six checked snapshot digests.
    expected_base = hashlib.sha256(
        b"".join(k.encode() + b"\0" + bytes.fromhex(v) for k, v in sorted(DIGESTS.items()))
    ).hexdigest()
    for label, ready, done, step in (
        ("shared", sft["ready"], sft["done"], 144),
        ("policy", policy[0], policy[-1], 16),
    ):
        assessment = raw["assessment"][label]
        marker = assessment["manifest"]
        require(
            done["adapter"] == f"/mnt/ht/{label}/adapter-{step:012d}"
            and marker["base_id"] == expected_base
            and marker["step"] == step
            and marker["run_fingerprint"] == ready["fingerprint"]
            and marker["files"]["adapter_model.safetensors"]["sha256"] == assessment["adapter_sha256"]
            and assessment["evaluation"]["checked_generations"] == 160,
            name,
        )

    first, next_worker = [event for event in policy if event["event"] == "ready"]
    start, restored = outage["after_step"], outage["restored"]
    require(
        (raw["snapshot"], raw["revision"], raw["seed"]) == (MODEL, REVISION, 42)
        and raw["runtime"]["hematrain"] == "0.1.0rc2"
        and raw["runtime"]["arch"] == "aarch64"
        and sft["done"]["step"] == 144
        and sft["done"]["samples"] == 576
        and sft["reopened"]["resumed"]
        and sft["reopened"]["adapter"] == sft["done"]["adapter"]
        and first["fingerprint"] == next_worker["fingerprint"] == raw["reopened"][0]["fingerprint"]
        and 4 <= outage["durable"] <= start < 16
        and outage["durable"] <= restored < 16
        and 0 < outage["seconds_to_ready"] < outage["elapsed_seconds"]
        and policy[-1] == outage["done"]
        and policy[-1]["resumed_from"] == restored
        and policy[-1]["samples"] == (16 - restored) * 4
        and policy[-1]["step"] == 16
        and raw["reopened"][-1]["resumed"]
        and raw["reopened"][-1]["step"] == 16
        and raw["reopened"][-1]["adapter"] == policy[-1]["adapter"],
        name,
    )
    for event, phase, world, step in (
        (sft["ready"], "sft", 2, 0),
        (first, "grpo", 2, 0),
        (next_worker, "grpo", 1, restored),
        (raw["reopened"][0], "grpo", 1, 16),
    ):
        require(
            (event["mode"], event["world"], event["step"]) == (phase, world, step)
            and event["strategy"] == "ddp"
            and event["global_batch"] == 4
            and event["device"] == "cpu"
            and event["backend"] == "gloo"
            and event["runtime"] == "0.1.0rc2"
            and event["indexer"] == "blood"
            and event["prefix_sharing"]
            and event["gradient_compression"] == "none",
            name,
        )

    def cursor(i):
        return {"epoch": (i - 1) // 8, "position": 4 * ((i - 1) % 8 + 1)}

    before, after = ([r for r in policy if r["event"] == "step" and r["world"] == n] for n in (2, 1))
    committed = before[:restored] + after
    require(
        next_worker["cursor"] == cursor(restored)
        and before[start - 1]["durable_step"] == outage["durable"]
        and [r["step"] for r in committed] == list(range(1, 17))
        and [r["step"] for r in after] == list(range(restored + 1, 17))
        and sum(r["tokens"] for r in after) == policy[-1]["tokens"]
        and any(r["grad_norm"] > 0 for r in after)
        and all(
            r["cursor"] == cursor(r["step"])
            and r["sequence_count"] == 16
            and r["tokens"] >= 16
            and math.isfinite(r["loss"])
            for r in committed
        )
        and sum(r["sequence_count"] for r in committed) == raw["committed_completions"] == 256
        and sum(r["tokens"] for r in committed) == raw["committed_tokens"],
        name,
    )
    scores = [
        check_scores(raw["assessment"][k]["evaluation"], 160, name)[0] for k in ("shared", "policy")
    ]
    return {
        "scores": scores,
        "completions": raw["committed_completions"],
        "tokens": raw["committed_tokens"],
        "after": start,
        "restored": restored,
        "seconds": outage["seconds_to_ready"],
        "file": name,
    }


def scaling():
    from .crossover import check_peer_digests

    guests = read("rc2/vm-loss")
    boots = guests["boot_digests"]
    check_peer_digests(boots)
    result = {}
    for layout in ("plain", "shared"):
        name = f"rc2/scale-{layout}"
        trial = read(name)
        digest = hashlib.sha256((RESULTS / (name + ".json")).read_bytes()).hexdigest()
        # One probe on both guests, six two-rank jobs and six one-rank jobs on guest A.
        for witness, boot, count in zip(guests["scale_witness"], boots, (13, 7), strict=True):
            require(
                witness["boot"] == boot
                and witness["kernel"].startswith("Linux ")
                and witness["runs"][layout] == dict(id=trial["id"], launches=count, report=digest),
                name,
            )
        result[layout] = paired_switch(trial, name=name, mode="sft", switch="scale_out")
    return result


def format_shift(layout):
    from .format_shift import ARMS, verify

    name = "rc2/qwen-" + layout
    data = read(name)
    verify(data, layout)
    trial = data["trial"]
    scored = data["grades"]
    return {
        "file": name,
        "launch": trial["launch_ratio"],
        "whole_wins": sum(t > 1 for t in launch_ratios(trial["runs"])),
        "l2": data["relative_l2"],
        "correct": [scored[k]["exact"] for k in ARMS],
        "changed": sum(a != b for a, b in zip(*(scored[k]["outcomes"] for k in ARMS), strict=True)),
        **data["positions"],
        **trial["paired"],
    }


def current_release():
    from .actions import verify

    verify(read("rc2/actions"), read("rc2/grpo-rc1"))
    return {
        "workflows": {size: workflow(size) for size in (1, 16)},
        "replays": release_replays(),
        "parity": parity("rc2/"),
        "drills": release_drills(),
        "guests": release_guests(),
        "scaling": scaling(),
        "speed": public_throughput(rc2=True),
        "quality": banking_scores(rc2=True),
        "crossover": [crossover(batch) for batch in (4, 8)],
        "guest_crossover": [crossover(batch, guests=True) for batch in (4, 8)],
        "formats": {k: format_shift(k) for k in ("instruction", "query")},
        "sharing": [crossover(batch, "standard") for batch in (4, 8)],
        "branch": long_prompt(),
        "long": rollout_control("long"),
        "sums": rollout_control("sums"),
        "sharded": shard_control(),
        "budgeted": shard_control(budgeted=True),
        "prefix": linux_prefix(),
        "codecs": {
            codec: network(f"rc2/linux-{codec}", limited=True, pretrained=True, candidate=codec)
            for codec in ("int8", "int12")
        },
    }


def render():
    data = {
        "current": current_release(),
        "speed": {
            "tiny": throughput("cpu", 1, 5),
            "pretrained": throughput("cpu-ddp", 2, 6),
            "plain": throughput("cpu-torch", 2, 6, baseline="torch"),
            "zero": throughput("cpu-zero", 2, 6, baseline="deepspeed"),
        },
        "rollout": rollout(),
        "compression": compression(),
        "quality": quality(),
        "banking": banking_scores(),
        "public_speed": public_throughput(),
        "windows": intervals(),
        "index": indexing(),
        "drift": objectives(),
        "public_drift": objectives(public=True),
        "recovery": recovery(),
        "parity": parity(),
        "network": {
            name + "-" + link: network(
                name + "-" + link, limited=link == "limited", pretrained=name == "smollm2"
            )
            for name in ("smollm2", "linux")
            for link in ("direct", "limited")
        },
    }
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("report.template.html").read_text()
    require(template.count("__MEASUREMENTS__") == 1, "template")
    return template.replace("__MEASUREMENTS__", payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = render()
    if args.check:
        if not REPORT.is_file() or REPORT.read_text() != output:
            raise SystemExit("stale evidence page; rerun python -m benchmarks.report")
    else:
        REPORT.write_text(output)
    print("Evidence receipts verified, report matches.")


if __name__ == "__main__":
    main()

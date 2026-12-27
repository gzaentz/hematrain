"""Validate the checked-in evidence and render the offline, interactive report."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median

from . import banking
from .compare import ATOL, RTOL, validate_pair
from .pretrained import MODEL, REVISION
from .rollout import GENERATIONS, LENGTH, MAX_LOG_GAP, MAX_TV, MODES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
REPORT = ROOT / "docs/evidence.html"
BANK_TRAIN_HASH = "047af85cb2614eccf4f938156e06d4928b916de2c69ace4c54ee8e0fcc167234"


def require(valid, receipt):
    if not valid:
        raise ValueError(f"inconsistent benchmark receipt: {receipt}")


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def check_medians(rows, metrics, name):
    for field, value in metrics.items():
        require(value == median(r[field] for r in rows), f"{name}/{field}")


def throughput(name, workers, count, *, baseline="trl", public=False):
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
    steps = 40 if baseline != "trl" or public else 8 if workers == 2 else 100
    for kind in ("hematrain", baseline):
        rows = runs[kind]
        require(len(rows) == count, name)
        check_medians(rows, data["median"][kind], name)
        for row in rows:
            require(row["steps"] == steps and row["warmup"] == (8 if workers == 2 else 12), name)
            require(row["tokens"] == (steps * 8 if workers == 2 else 26400), name)
            require(row["tokens_per_second"] == row["tokens"] / row["seconds"], name)
            require(row["losses"][-1] == row["final_loss"], name)
        result[kind] = {"trials": [x["tokens_per_second"] for x in rows], **data["median"][kind]}
    return result


def public_throughput():
    dataset = dict(name="PolyAI/BANKING77", revision=banking.REVISION, rows=192, sha256=BANK_TRAIN_HASH)
    results = {}
    for baseline in ("torch", "deepspeed", "trl", "trl-shared"):
        name = "public-" + baseline
        rejected = name + "-rejected"
        have = [s for s in (name, rejected) if (RESULTS / (s + ".json")).is_file()]
        require(len(have) == 1, name)
        entry = read(have[0])
        if have[0] == name:
            require(entry["environment"]["dataset"] == dataset, name)
            result = throughput(name, 2, 6, baseline=baseline, public=True)
            pairs = zip(result["hematrain"]["trials"], result[baseline]["trials"], strict=True)
            results[baseline] = {
                "file": name,
                "gap": result["max_gap"],
                "native": result["hematrain"]["tokens_per_second"],
                "reference": result[baseline]["tokens_per_second"],
                "wins": sum(a > b for a, b in pairs),
            }
        else:
            require(entry["accepted"] is False and entry["dataset"] == dataset, rejected)
            require(
                entry["work"] == dict(warmup=8, steps=40, global_batch=4, samples=160, tokens=320),
                rejected,
            )
            require((entry["rtol"], entry["atol"]) == (RTOL, ATOL), rejected)
            require(not any("second" in k for k in entry), rejected)
            a, b = (entry[k + "_warmup"] + entry[k] for k in ("hematrain", baseline))
            require(len(a) == len(b) == 48, rejected)
            pairs = list(zip(a, b, strict=True))
            bad = [
                i
                for i, (x, y) in enumerate(pairs, 1)
                if not math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL)
            ]
            gap = max(abs(x - y) for x, y in pairs)
            require(
                bad and bad == entry["mismatched_steps"] and entry["max_abs_loss_difference"] == gap,
                rejected,
            )
            results[baseline] = {"file": rejected, "gap": gap, "rejected": bad}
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


def network(name, *, limited, pretrained, candidate="diloco"):
    data = read(name)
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
        require(candidate == "fp16" and settings["gradient_compression"] == "fp16", name)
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


def banking_scores():
    """Check the six arms against the same data and optimizer budgets."""
    runs = read("banking")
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
                "4bffd5adf45d94e7748bb54ea2e42ec5ced9677ce9d35a6858e8d32b7138740c",
                "a0bed34f8e98d233e914c8fc00feb1cdf4b21136d5f214df0f37df5d209dda46",
            ],
            "fixed split contents",
        )
        require(run["base"] == runs[0]["base"] and run["base"]["checked_generations"] == 160, "base")
        scores = {"base": check_scores(run["base"], 160, "base scoring")}
        for name in ("ddp", "fp16", "diloco", "diloco_lower", "grpo", "grpo_diloco"):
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
            if name == "fp16":
                fixed.update(gradient_compression="fp16")
            if is_policy:
                fixed.update(
                    generations=4, temperature=1.25, policy_updates=2, max_new_tokens=4, beta=0.02
                )
                require(row["completions"] == 128 and 0 < row["nonconstant_reward_groups"] <= 32, name)
                require(row["initial_adapter_sha256"] == run["ddp"]["adapter_sha256"], name)
            else:
                require(row["training"]["tokens"] == 1152, name)
            require(config == fixed and (row["global_batch"], row["micro_batch"]) == (4, 2), name)
            require(0 < row["nonzero_gradient_reports"] <= steps // config.get("local_steps", 1), name)
            require(row["trainable"] == 460800 and len(row["adapter_sha256"]) == 64, name)
            require(row["training"]["step"] == steps and row["training"]["samples"] == steps * 4, name)
            require(row["evaluation"]["checked_generations"] == 160, name)
            scores[name] = check_scores(row["evaluation"], 160, name)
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


def parity():
    proof = read("parity")
    require(proof["passed"] and set(proof["comparisons"]) == {"ddp2", "fsdp2", "hsdp4"}, "parity")
    values = {}
    for kind, group in proof["comparisons"].items():
        steps = group["steps"]
        require(
            len(steps) == 6 and all(s["passed"] and s["same_tokens_and_cursor"] for s in steps), kind
        )
        values[kind] = max(s["max_adapter_abs_diff"] for s in steps)
    for name in ("diloco-parity", "grpo-diloco-parity"):
        proof = read(name)
        require(proof["passed"] and [x["step"] for x in proof["checkpoints"]] == [2, 4, 6], name)
        values[name] = max(s["max_adapter_abs_diff"] for s in proof["checkpoints"])
    proof = read("resize")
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


def render():
    data = {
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

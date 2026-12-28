"""Qualification must fail closed before publishing a misleading speed ratio."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.fleet import measured, race, variant
from hematrain import __version__


def job():
    source = json.loads(Path("examples/grpo.json").read_text())
    source["cluster"].update(
        nodes=[{"host": x, "address": "10.0.0." + str(i + 1)} for i, x in enumerate(("a", "b"))],
        target_nodes=2,
        workers=2,
    )
    return source


def events(spec):
    shared = spec["train"]["prefix_sharing"]
    ready = dict(
        event="ready",
        step=0,
        world=4,
        mode="grpo",
        strategy="ddp",
        global_batch=4,
        trainable=32,
        total=128,
        prefix_sharing=shared,
        retain_rollout_weights=False,
        gradient_compression="none",
        workload="matched inputs",
        runtime=__version__,
        device="cpu",
        dtype="float32",
        backend="gloo",
        accelerator=None,
    )
    steps = [
        dict(
            event="step",
            attempt=0,
            step=i,
            world=4,
            tokens=32,
            elapsed=i * (1 if shared else 2),
            committed=i == 4,
            checkpoint_requested=i == 4,
            sequence_count=32,
            reward_mean=0.5,
            zero_std_group_fraction=0.25,
            loss=0.25,
        )
        for i in range(1, 5)
    ]
    done = dict(event="done", step=4, resumed_from=0, peak_rss_bytes=100, peak_cuda_bytes=0)
    clock = dict(
        event="benchmark",
        world=4,
        warmup=1,
        steps=2,
        action_sha256="a" * 64,
        seconds=2.5 if shared else 5,
    )
    return [ready, *steps[:-1], clock, steps[-1], done]


def test_guest_launch_witnesses_must_cover_the_requested_placement():
    spec = variant(job(), "prefix_sharing", True, 4, "one")
    spec["train"]["benchmark_warmup"] = 1
    left, right = (dict(event="guest_boot", digest=c * 64) for c in "ba")
    ordinary = events(spec)
    result, _ = measured([left, right, *ordinary], spec, 1, 2)
    assert result["boot_digests"] == ["a" * 64, "b" * 64]
    for incomplete in ([left], [right, right], [left, right, left]):
        with pytest.raises(RuntimeError, match="kernel witness"):
            measured([*incomplete, *ordinary], spec, 1, 2)


def test_alternation_validation_and_isolated_paths(monkeypatch):
    source = job()
    original = deepcopy(source)
    calls = []
    times = iter((0, 10, 11, 25, 26, 56, 57, 77))
    monkeypatch.setattr("benchmarks.fleet.perf_counter", lambda: next(times))

    def execute(command, spec):
        calls.append((command, spec))
        return events(spec)

    seen = []
    result = race(source, "prefix_sharing", 1, 2, 2, execute, on_pair=seen.append)
    assert [row["trial"] for row in seen] == [1, 2]
    for i, row in enumerate(seen):
        assert row["id"] == result["id"]
        assert row["environment"] == result["environment"]
        assert row["runs"] == {arm: records[i] for arm, records in result["runs"].items()}
    assert result["paired"] == {"ratios": [2, 2], "median": 2, "wins": 2}
    assert result["launch_ratio"] == (14 / 10 + 30 / 20) / 2
    assert result["runs"]["hematrain"][0]["seconds"] == 2.5
    for key, arm in result["runs"].items():
        assert all(r["prefix_sharing"] is (key == "hematrain") for r in arm)
        assert all(r["retain_rollout_weights"] is False for r in arm)
    assert source == original
    assert [c for c, s in calls] == ["probe", "run", "run", "run", "run"]
    assert [s["train"]["prefix_sharing"] for c, s in calls[1:]] == [True, False, False, True]
    outputs = {s["train"]["output"] for _, s in calls}
    assert len(outputs) == 5 and source["train"]["output"] not in outputs
    assert all(s["cluster"]["retries"] == 0 for c, s in calls)
    assert all(s["train"]["steps"] == s["train"]["checkpoint_every"] == 4 for c, s in calls)
    assert "10.0.0." not in json.dumps(result)


@pytest.mark.parametrize(
    "area,key,bad",
    [
        (0, "workload", "different"),
        (0, "dtype", "bfloat16"),
        (0, "world", 2),
        (0, "prefix_sharing", True),
        (0, "retain_rollout_weights", True),
        (0, "runtime", "mismatch"),
        (0, "backend", "nccl"),
        (1, "reward_mean", 0.4),
        (1, "loss", 0.252),
        (2, "tokens", 45),
        (1, "sequence_count", 31),
        (1, "checkpoint_requested", True),
        (2, "attempt", 1),
        (3, "elapsed", 0),
        (4, "seconds", 0),
        (4, "warmup", 2),
        (4, "steps", 4),
        (4, "action_sha256", "b" * 64),
        (4, "action_sha256", "invalid"),
    ],
)
def test_reject_unmatched_trials(area, key, bad):
    def execute(command, spec):
        rows = events(spec)
        if command == "run" and not spec["train"]["prefix_sharing"]:
            rows[area][key] = bad
        return rows

    seen = []
    with pytest.raises(RuntimeError):
        race(job(), "prefix_sharing", 1, 2, 2, execute, on_pair=seen.append)
    assert not seen


def test_gpu_report_requires_real_cuda_peak_and_correct_backend():
    spec = variant(job(), "prefix_sharing", True, 4, "unique")
    spec["train"].update(device="cuda", benchmark_warmup=1)
    rows = events(spec)
    rows[0].update(device="cuda", backend="nccl", accelerator="test")
    with pytest.raises(RuntimeError):
        measured(rows, spec, 1, 2)
    rows[-1].update(peak_cuda_bytes=25)
    assert measured(rows, spec, 1, 2)[0]["peak_cuda_bytes"] == 25
    with pytest.raises(ValueError):
        race(job(), "prefix_sharing", 1, 2, 3, None)
    with pytest.raises(ValueError):
        variant(job(), "retain_rollout_weights", True, 4, "bad")


def scaling_job():
    source = json.loads(Path("examples/local.json").read_text())
    source["cluster"].update(
        nodes=[{"host": name, "address": "10.0.0." + str(i + 1)} for i, name in enumerate(("a", "b"))],
        min_nodes=1,
        target_nodes=2,
        workers=2,
        global_batch=8,
        micro_batch=2,
    )
    source["train"].update(prefix_sharing=True)
    return source


def test_scaling_changes_only_placement_and_records_actual_ranks(monkeypatch):
    source = scaling_job()
    calls = []
    timer = iter((0, 9, 10, 22, 23, 35, 36, 45))
    monkeypatch.setattr("benchmarks.fleet.perf_counter", lambda: next(timer))

    def execute(command, spec):
        calls.append((command, spec))
        n = spec["cluster"]["target_nodes"]
        rows = events(spec)
        rows[0].update(global_batch=8, mode="sft")
        for row in rows:
            if "world" in row:
                row["world"] = 2 * n
        clock = next(r for r in rows if r["event"] == "benchmark")
        clock["seconds"] = 6 if n == 1 else 4
        return rows

    result = race(source, "scale_out", 1, 2, 2, execute)
    assert [s["cluster"]["target_nodes"] for _, s in calls] == [2, 2, 1, 1, 2]
    for _, spec in calls:
        assert spec["cluster"]["global_batch"] == 8 and spec["cluster"]["micro_batch"] == 2
        assert spec["train"]["prefix_sharing"] and "scale_out" not in spec["train"]
    assert source == scaling_job()
    assert "world" not in result["environment"]
    assert [r["world"] for r in result["runs"]["hematrain"]] == [4, 4]
    assert [r["world"] for r in result["runs"]["standard"]] == [2, 2]
    assert [r["accumulate"] for r in result["runs"]["hematrain"]] == [1, 1]
    assert [r["accumulate"] for r in result["runs"]["standard"]] == [2, 2]
    assert result["prefix_sharing"] and result["launch_ratio"] == 12 / 9
    monkeypatch.undo()
    assert result["paired"]["median"] == 1.5 and result["parallel_efficiency"] == 0.75
    assert (result["hosts"], result["reference_hosts"]) == (2, 1)
    with pytest.raises(RuntimeError, match="native benchmark window"):
        race(source, "scale_out", 1, 2, 2, lambda command, spec: execute(command, source))


@pytest.mark.parametrize(
    "section,override",
    [
        ("cluster", {"global_batch": 6}),
        ("cluster", {"min_nodes": 2}),
        ("cluster", {"target_nodes": 3}),
        ("train", {"strategy": "fsdp"}),
        ("train", {"mode": "grpo"}),
        ("train", {"gradient_compression": "fp16"}),
    ],
)
def test_scaling_rejects_nonmatching_work(section, override):
    source = scaling_job()
    source[section].update(override)
    with pytest.raises(ValueError, match="scale_out"):
        variant(source, "scale_out", True, 4, "bad")


def test_budget_is_disabled_for_control_and_verified_for_candidate():
    source = job()
    source["train"].update(
        strategy="fsdp", prefix_sharing=True, retain_rollout_weights=True, rollout_weight_budget_mib=256
    )
    control = variant(source, "retain_rollout_weights", False, 4, "off")
    assert "rollout_weight_budget_mib" not in control["train"]
    candidate = variant(source, "retain_rollout_weights", True, 4, "on")
    candidate["train"]["benchmark_warmup"] = 1
    seq = events(candidate)
    seq[0].update(
        strategy="fsdp",
        retain_rollout_weights=True,
        retained_weight_bytes=192 << 20,
        retained_units=4,
        sharded_units=11,
    )
    with pytest.raises(RuntimeError, match="native benchmark window"):
        measured(seq, candidate, 1, 2)
    seq[0]["rollout_weight_budget_mib"] = 256
    record, _ = measured(seq, candidate, 1, 2)
    assert record["retained_units"] == 4 and record["retained_weight_bytes"] == 192 << 20
    seq[0]["retained_weight_bytes"] = (256 << 20) + 1
    with pytest.raises(RuntimeError, match="invalid rollout weight plan"):
        measured(seq, candidate, 1, 2)


def test_full_retention_varies_only_the_positive_limit_and_rejects_no_change():
    source = job()
    source["train"].update(strategy="fsdp", prefix_sharing=True, retain_rollout_weights=True)
    with pytest.raises(ValueError, match="positive"):
        variant(source, "full_retention", True, 4, "off")
    source["train"]["rollout_weight_budget_mib"] = 256
    original = deepcopy(source)

    def execute(command, spec):
        cfg = spec["train"]
        assert cfg["prefix_sharing"] and cfg["retain_rollout_weights"]
        limit = cfg["rollout_weight_budget_mib"]
        count = 5 if limit == 256 else 7
        rows = events(spec)
        rows[0].update(
            strategy="fsdp",
            retain_rollout_weights=True,
            retained_weight_bytes=count * (40 << 20),
            retained_units=count,
            sharded_units=7,
            rollout_weight_budget_mib=limit,
        )
        return rows

    result = race(source, "full_retention", 1, 2, 2, execute)
    assert source == original
    for label, cap in (("hematrain", 0), ("standard", 256)):
        assert [r["rollout_weight_budget_mib"] for r in result["runs"][label]] == [cap, cap]
    source["train"]["rollout_weight_budget_mib"] = 512
    with pytest.raises(RuntimeError, match="did not reduce"):
        race(source, "full_retention", 1, 2, 2, execute)

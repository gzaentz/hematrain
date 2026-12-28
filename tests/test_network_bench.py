import copy
import json

import pytest

from benchmarks.network import compare


def fake_events(spec):
    strategy = spec["train"]["strategy"]
    width = 4 if strategy == "diloco" else 1
    events = [
        {
            "event": "ready",
            "world": 2,
            "attempt": 0,
            "step": 0,
            "strategy": strategy,
            "gradient_compression": spec["train"].get("gradient_compression", "none"),
            "global_batch": 4,
            "replicas": 2 if width == 4 else 1,
            "trainable": 10,
        }
    ]
    for step in range(width, 49, width):
        event = {
            "event": "step",
            "step": step,
            "world": 2,
            "attempt": 0,
            "committed": step % 16 == 0,
            "checkpoint_seconds": 0.125 if step % 16 == 0 else 0,
            "tokens": width * 12,
            "loss": 1.0,
        }
        if width == 4:
            event.update(local_steps=4, replicas=2, delta_bytes_per_leader=40)
        events.append(event)
    events.append(
        {
            "event": "done",
            "step": 48,
            "resumed_from": 0,
            "samples": 192,
            "tokens": 576,
            "seconds": 2.0,
            "peak_rss_bytes": 1024,
            "final_loss": 1.0,
            "adapter": spec["train"]["output"] + "/adapter",
        }
    )
    return events


def test_matched_trials_alternate_and_hide_hosts():
    job = {
        "cluster": {"nodes": [{"host": "original", "address": "original"}], "port": 29650},
        "train": {"data": "/lab/examples/sft", "output": "/shared/copy", "strategy": "fsdp"},
    }
    original = copy.deepcopy(job)
    specs = []
    counter = 0

    def execute(peer, *args):
        nonlocal counter
        if args[0] == "cat":
            counter += 100
            return f"{counter} {counter}"
        assert args[0] == "python3"
        return json.dumps({"loss": 1.5, "tokens": 24, "examples": 8})

    def launch(mode, spec):
        assert mode == "run"
        specs.append(copy.deepcopy(spec))
        return fake_events(spec)

    report = compare(job, ["private-a", "private-b"], execute, launch, 3)
    assert job == original
    assert [s["train"]["strategy"] for s in specs] == [
        "ddp",
        "diloco",
        "diloco",
        "ddp",
        "ddp",
        "diloco",
    ]
    assert len({s["train"]["output"] for s in specs}) == 6
    assert all(s["cluster"]["workers"] == 1 and len(s["cluster"]["nodes"]) == 2 for s in specs)
    assert all(s["cluster"]["retries"] == 0 for s in specs)
    assert all("local_steps" not in s["train"] for s in specs if s["train"]["strategy"] == "ddp")
    assert report["median"]["ddp"]["logical_tensor_bytes_per_participant"] == 40 * 48
    assert report["median"]["diloco"]["logical_tensor_bytes_per_participant"] == 40 * 12
    assert report["median"]["diloco"]["checkpoint_seconds"] == 0.375
    assert report["runs"][0]["checkpoint_times"] == [0.125] * 3
    assert "private-" not in json.dumps(report)


def test_rejects_incorrect_delta_payload():
    from benchmarks.network import _verify

    spec = {"train": {"strategy": "diloco", "output": "/shared/compare-test"}}
    events = fake_events(spec)
    events[1]["delta_bytes_per_leader"] = 39
    with pytest.raises(RuntimeError, match="payload"):
        _verify(events, "diloco")


def test_fp16_changes_only_gradient_precision_and_checks_actual_worker():
    from benchmarks.network import _spec, _verify

    base = {"cluster": {}, "train": {"strategy": "diloco", "local_steps": 4}}
    plain = _spec(base, ["a", "b"], "ddp", "one", pretrained=True)
    compressed = _spec(base, ["a", "b"], "fp16", "two", pretrained=True)
    plain["train"].update(gradient_compression="fp16", output=compressed["train"]["output"])
    assert compressed == plain
    events = fake_events(compressed)
    verified = _verify(events, "fp16")
    assert verified["syncs"] == 48 and verified["logical_tensor_bytes_per_participant"] == 10 * 2 * 48
    del events[0]["gradient_compression"]
    with pytest.raises(RuntimeError, match="unexpected benchmark"):
        _verify(events, "fp16")


def test_rejects_single_peer_and_invalid_repeats():
    with pytest.raises(ValueError, match="distinct"):
        compare({}, ["a"], None, None, 1)
    with pytest.raises(ValueError, match="repeats"):
        compare({}, ["a", "b"], None, None, 0)


@pytest.mark.parametrize("codec,bytes_per_step", [("int8", 14), ("int12", 19)])
def test_network_comparison_accounts_for_block_scales(codec, bytes_per_step):
    from benchmarks.network import _spec, _verify

    spec = _spec({"cluster": {}, "train": {}}, ["a", "b"], codec, "id", pretrained=True)
    assert spec["train"]["strategy"] == "ddp"
    assert spec["train"]["gradient_compression"] == codec
    events = fake_events(spec)
    for invalid in (None, bytes_per_step - 1, bytes_per_step + 1, bytes_per_step + 4):
        events[0]["packed_gradient_bytes"] = invalid
        with pytest.raises(RuntimeError, match="payload"):
            _verify(events, codec, pretrained=True)
    events[0]["packed_gradient_bytes"] = bytes_per_step
    assert _verify(events, codec)["logical_tensor_bytes_per_participant"] == 48 * bytes_per_step


def test_prefix_comparison_isolates_variable_and_public_inputs(monkeypatch):
    from benchmarks import fleet
    from benchmarks.network import prefix_study

    runs = []
    files = {}

    def race(job, switch, warmup, steps, repeats, execute, *, on_pair):
        assert callable(on_pair)
        assert switch == "prefix_sharing" and repeats == 6
        runs.append((copy.deepcopy(job), warmup, steps))
        return {"timed": job["train"]["mode"]}

    def launch(command, job):
        assert command == "run" and job["train"]["steps"] == 144
        return [
            dict(
                event="done", step=144, resumed_from=0, tokens=1152, samples=576, adapter="/shared/fixed"
            )
        ]

    monkeypatch.setattr(fleet, "race", race)
    result = prefix_study(
        {"cluster": {}, "train": {}},
        ["a", "b"],
        launch,
        6,
        [[{"row": i} for i in range(n)] for n in (192, 32, 160)],
        files.__setitem__,
    )
    assert [len(text.splitlines()) for text in files.values()] == [192, 32]
    assert result["grpo"]["timed"] == "grpo"
    (first, w1, n1), (second, w2, n2) = runs
    assert (w1, n1, w2, n2) == (8, 40, 2, 6)
    assert first["cluster"] == second["cluster"]
    assert second["train"]["adapter"] == "/shared/fixed"
    assert "adapter" not in first["train"]


@pytest.mark.parametrize("share", [False, True])
def test_precision_workflow_isolates_seed_and_precision(share):
    import hashlib
    import itertools

    from benchmarks.network import precision_study
    from hematrain import __version__

    files = {}
    inputs = [[{"example": i} for i in range(n)] for n in (192, 32, 160)]
    counters = itertools.count(0, 100)
    outputs = set()

    def execute(peer, *args, **kwargs):
        if args[0] == "cat":
            return f"{next(counters)} {next(counters)}"
        assert len(kwargs["stdin"].splitlines()) == 160
        export, parent = args[-2:]
        assert not parent or parent in outputs
        return json.dumps(
            dict(
                initial_adapter_sha256=hashlib.sha256(parent.encode()).hexdigest() if parent else None,
                adapter_sha256=hashlib.sha256(export.encode()).hexdigest(),
            )
        )

    def launch(mode, spec):
        cfg = spec["train"]
        assert mode == "run" and spec["cluster"]["retries"] == 0
        assert cfg["output"] not in outputs
        if cfg["mode"] == "grpo":
            assert cfg["adapter"] + "-policy" == cfg["output"]
        outputs.add(cfg["output"])
        n = cfg["steps"]
        return [
            dict(
                event="ready",
                attempt=0,
                step=0,
                indexer="blood",
                mode=cfg["mode"],
                world=2,
                gradient_compression=cfg.get("gradient_compression", "none"),
                strategy="ddp",
                prefix_sharing=cfg.get("prefix_sharing", False),
                runtime=__version__,
                workload="mock",
                device="cpu",
                backend="gloo",
                dtype="float32",
                accelerator=None,
                trainable=460800,
                total=135436608 if cfg["mode"] == "grpo" else 134975808,
                global_batch=4,
            ),
            *(
                dict(
                    event="step",
                    step=i,
                    world=2,
                    attempt=0,
                    committed=i % cfg["checkpoint_every"] == 0,
                    grad_norm=1.0,
                    loss=1.0,
                    tokens=8,
                )
                for i in range(1, n + 1)
            ),
            dict(
                event="done",
                step=n,
                resumed_from=0,
                samples=4 * n,
                tokens=8 * n,
                seconds=1.0,
                peak_cuda_bytes=0,
                peak_rss_bytes=1000,
                adapter=cfg["output"],
            ),
        ]

    study = precision_study(
        {"cluster": {}, "train": {}},
        ["node-a", "node-b"],
        launch,
        execute,
        inputs,
        files.__setitem__,
        share=share,
    )
    rows = study["trials"]
    control, candidate = ("fp16", "fp16-prefix") if share else ("ddp", "fp16")
    assert [(r["seed"], r["arm"]) for r in rows] == [
        (42, control),
        (42, candidate),
        (43, candidate),
        (43, control),
        (44, control),
        (44, candidate),
    ]
    assert len(files) == 2 and len(outputs) == 12 and "node-a" not in json.dumps(study)
    for row in rows:
        assert row["sft"]["adapter_sha256"] == row["grpo"]["initial_adapter_sha256"]
        for mode in ("sft", "grpo"):
            assert row[mode]["peer_interface_bytes"] == [dict(tx=400, rx=400)] * 2
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        for mode in ("sft", "grpo"):
            a, b = (r[mode]["settings"].copy() for r in (first, second))
            if share:
                assert a["gradient_compression"] == b["gradient_compression"] == "fp16"
                assert {a.pop("prefix_sharing", False), b.pop("prefix_sharing", False)} == {True, False}
            else:
                assert {
                    a.pop("gradient_compression", "none"),
                    b.pop("gradient_compression", "none"),
                } == {
                    "fp16",
                    "none",
                }
            assert a == b


def test_reject_existing_report_before_starting_lab(tmp_path, monkeypatch):
    import sys

    from tools import network_lab

    path = tmp_path / "saved.json"
    path.write_text("do not overwrite")
    monkeypatch.setattr(sys, "argv", ["lab", "--context", "x", "--binary", "y", "--report", str(path)])
    with pytest.raises(SystemExit) as err:
        network_lab.main()
    assert err.value.code == 2 and path.read_text() == "do not overwrite"


@pytest.mark.parametrize("bad", ["0", "-1 2", "a b", "1 2 3", None])
def test_counter_sample_needs_both_directions(bad):
    from benchmarks.network import _counters

    with pytest.raises(RuntimeError, match="counter"):
        _counters(["a", "b"], lambda *args: bad)


def test_traffic_cross_checks_transmit_and_receive():
    from benchmarks.network import traffic

    start = [dict(tx=10, rx=10)] * 2
    end = [dict(tx=20_000_000, rx=18_000_000), dict(tx=18_000_001, rx=20_000_005)]
    assert traffic(start, end)[1]["tx"] == 17_999_991
    for value in (9, 10, 1_000_000):
        end[1]["rx"] = value
        with pytest.raises(RuntimeError, match="counter"):
            traffic(start, end)


def test_precision_time_needs_all_six_grades_and_exact_inputs(monkeypatch):
    from benchmarks import report

    read = report.read
    data = read("rc2/linux-precision")
    monkeypatch.setattr(report, "read", lambda k: data if k == "rc2/linux-precision" else read(k))
    trials = data["precision"]["trials"]

    def score(row, correct):
        row["grpo"]["evaluation"].update(
            outcomes=[2] * correct + [0] * (160 - correct), exact_with_eos=correct, correct_code=correct
        )

    for trial in trials:
        score(trial, 144)
    assert len(report.precision_study()["paired"]) == 3
    for trial in trials:
        score(trial, 143)
        assert not report.precision_study()["paired"]
        score(trial, 144)
    for stage, field in [("sft", "input_sha256"), ("grpo", "initial_adapter_sha256")]:
        original = trials[3][stage][field]
        trials[3][stage][field] = "0" * 64
        with pytest.raises(ValueError, match="linux-precision"):
            report.precision_study()
        trials[3][stage][field] = original
    trials[3]["sft"]["worker"]["workload"] = "a" * 64
    with pytest.raises(ValueError, match="linux-precision"):
        report.precision_study()

"""A new controller must be able to reject incomplete or misattributed lab logs."""

import json
import zipfile

import pytest

from benchmarks import guest, report


def test_capture_times_the_first_eligible_failure_and_rejects_partial_runs(tmp_path, monkeypatch):
    stream = [
        dict(event="step", world=2, attempt=0, step=i, durable_step=d)
        for i, d in ((5, 4), (6, 4), (7, 4))
    ]
    stream.extend(
        [
            dict(event="ready", world=1, step=4),
            dict(event="done", step=16, resumed_from=4),
        ]
    )
    times = iter([2, 6, 19, 24])
    monkeypatch.setattr(guest.time, "perf_counter", lambda: next(times))
    calls = []
    rows = [json.dumps(r) + "\n" for r in stream]

    def request():
        calls.append(len(guest.events(tmp_path, "loss")))

    saved = guest.capture(tmp_path, rows, request)
    assert calls == [2]
    assert saved["after_step"] == 6 and saved["durable"] == saved["restored"] == 4
    assert saved["seconds_to_ready"] == 13 and saved["elapsed_seconds"] == 22
    assert json.loads((tmp_path / "failure.json").read_bytes()) == saved
    failed = tmp_path / "incomplete"
    failed.mkdir()
    times = iter([0, 1, 2])
    with pytest.raises(ValueError, match="did not recover"):
        guest.capture(failed, rows[:-1], lambda: None)
    assert not (failed / "failure.json").exists()


def test_witness_rejects_a_missing_guest_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(guest, "boot", lambda _: "0" * 64)
    monkeypatch.setattr(guest, "fetch", lambda *_: b"Linux aarch64")
    monkeypatch.setattr(guest, "launches", lambda *_: ["0" * 64] * 12)
    with pytest.raises(ValueError, match="launches"):
        guest.witness(tmp_path)
    assert not (tmp_path / "boots.json").exists()


def test_guest_sources_match_wheel_and_both_runtimes(tmp_path):
    compile(guest.RUNTIME, "guest-runtime", "exec")
    wheel = tmp_path / "worker.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in ("training.py", "distributed.py", "prefix.py"):
            archive.writestr("hematrain/" + name, "# worker")
            (tmp_path / name).write_text("# worker")
        archive.writestr("other/unrelated.py", "# ignored")
    source = guest.wheel_source_digest(wheel)
    assert source == guest.worker_source_digest(tmp_path)
    a = dict(kernel="a", torch="2", worker_source_sha256=source)
    b = dict(a, kernel="b")
    guest.check_runtimes([a, b], source)
    with pytest.raises(ValueError, match="mismatch"):
        guest.check_runtimes([a, dict(b, torch="3")], source)
    with pytest.raises(ValueError, match="mismatch"):
        guest.check_runtimes([a, b], "0" * 64)
    with pytest.raises(ValueError, match="mismatch"):
        guest.check_runtimes([dict(a, worker_source_sha256="invalid")] * 2)


def test_report_reconstructs_committed_trace_before_counting_completions():
    def cursor(step):
        return (
            dict(epoch=(step - 1) // 8, position=4 * ((step - 1) % 8 + 1))
            if step
            else dict(epoch=0, position=0)
        )

    def ready(step, world):
        return dict(
            event="ready", mode="grpo", step=step, global_batch=4, cursor=cursor(step), world=world
        )

    def batch(i, n):
        return dict(
            event="step",
            step=i,
            world=n,
            cursor=cursor(i),
            tokens=32,
            sequence_count=32,
            loss=0.1,
            grad_norm=1.0,
            durable_step=(i // 4) * 4,
        )

    events = [
        ready(0, 2),
        *(batch(i, 2) for i in range(1, 7)),
        ready(4, 1),
        *(batch(i, 1) for i in range(5, 13)),
        dict(event="done", step=12, samples=32, tokens=256),
    ]
    raw = dict(
        grpo=dict(events=events),
        loss_phase="grpo",
        recovered_step=4,
        observed_step_at_loss=6,
        durable_step_at_loss=4,
        grpo_nonzero_reports=12,
        grpo_total_reports=12,
    )
    events[5]["grad_norm"] = 0.0  # Rolled back
    report.check_drill_trajectory(raw, "grpo", "recovery")
    for index, key, bad in (
        (1, "sequence_count", 31),
        (6, "durable_step", 0),
        (7, "cursor", cursor(6)),
        (8, "grad_norm", 0.0),
        (8, "step", 7),
        (-1, "tokens", 255),
    ):
        old = events[index][key]
        events[index][key] = bad
        with pytest.raises(ValueError, match="recovery"):
            report.check_drill_trajectory(raw, "grpo", "recovery")
        events[index][key] = old


def test_guest_report_binds_policy_to_supervised_export_and_every_step():
    record = report.read("rc2/vm-loss")
    assert report.check_guest_run(record)["completions"] == 256
    removed = record["sft"]["steps"].pop()
    with pytest.raises(ValueError, match="vm-loss"):
        report.check_guest_run(record)
    record["sft"]["steps"].append(removed)
    parent = record["assessment"]["shared"]
    parent["adapter_sha256"] = "1" * 64
    parent["manifest"]["files"]["adapter_model.safetensors"]["sha256"] = parent["adapter_sha256"]
    with pytest.raises(ValueError, match="vm-loss"):
        report.check_guest_run(record)


def test_scaling_rejects_substituted_controller_or_guest_measurements(monkeypatch):
    read = report.read
    trial = read("rc2/scale-plain")
    monkeypatch.setattr(report, "read", lambda k: trial if k == "rc2/scale-plain" else read(k))
    assert report.scaling()["plain"]["file"] == "rc2/scale-plain"
    original = trial["environment"]["workload"]
    trial["environment"]["workload"] = "a" * 64
    with pytest.raises(ValueError, match="scale-plain"):
        report.scaling()
    trial["environment"]["workload"] = original
    trial["runs"]["standard"][0]["boot_digests"] = ["f" * 64]
    with pytest.raises(ValueError, match="scale-plain"):
        report.scaling()


def test_rejected_guest_comparison_still_needs_its_rank_proof(monkeypatch):
    read = report.read
    key = "rc2/vm-trl-4-rejected"
    trace = read(key)
    monkeypatch.setattr(report, "read", lambda name: trace if name == key else read(name))
    diagnostic = report.guest_reference("trl", 4)
    assert diagnostic["rejected"] and "median" not in diagnostic
    trace["native_sources"][0] = "a" * 64
    with pytest.raises(ValueError, match="vm-trl-4"):
        report.guest_reference("trl", 4)
    trace["native_sources"][0] = report.RC2_WORKER
    trace["mismatched_steps"].pop()
    with pytest.raises(ValueError, match="vm-trl-4"):
        report.guest_reference("trl", 4)

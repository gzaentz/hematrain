"""Benchmark guardrails are release criteria, even on hosts without TRL."""

import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks import compare
from benchmarks.compare import validate_pair
from benchmarks.network import _spec
from benchmarks.pretrained import records


def test_paired_comparison_refuses_drift_even_when_final_loss_matches(tmp_path):
    one = dict(steps=2, samples=8, tokens=16, warmup=8, global_batch=4, losses=[1.0, 0.9])
    path = tmp_path / "failure.json"
    validate_pair(one, {**one, "losses": [1.00001, 0.9]}, 1, path)
    assert not path.exists()
    with pytest.raises(RuntimeError, match="step 9"):
        validate_pair(one, {**one, "losses": [1.001, 0.9]}, 1, path)
    d = json.loads(path.read_text())
    assert d["mismatched_steps"] == [9] and not d["accepted"]
    assert "tokens_per_second" not in d and "seconds" not in d
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_pair(one, {**one, "losses": [1.0]}, 1)
    with pytest.raises(RuntimeError, match="workload"):
        validate_pair(one, {**one, "tokens": 15}, 1)


def test_disjoint_prompts_and_balanced_holdout():
    splits = [list(records(i)) for i in range(3)]
    assert [len(x) for x in splits] == [64, 16, 24]
    prompts = [row["prompt"] for split in splits for row in split]
    assert len(set(prompts)) == len(prompts)
    for code in "ABCD":
        assert sum(row["response"] == code for row in splits[-1]) == 6


def test_new_trl_pair_cannot_skip_warmup_validation(tmp_path):
    native = dict(
        steps=1, samples=4, tokens=8, warmup=2, global_batch=4, losses=[0.6], warmup_losses=[1.0, 0.8]
    )
    diagnostic = tmp_path / "drift.json"
    with pytest.raises(RuntimeError, match="step 2"):
        validate_pair(
            native, dict(native, warmup_losses=[1.0, 0.7]), 1, diagnostic, workload={"name": "example"}
        )
    row = json.loads(diagnostic.read_text())
    assert row["mismatched_steps"] == [2] and row["dataset"] == {"name": "example"}
    assert row["trl_warmup"] == [1.0, 0.7] and row["hematrain_warmup"] == [1.0, 0.8]
    with pytest.raises(RuntimeError, match="incomplete warmup"):
        validate_pair(native, {k: v for k, v in native.items() if k != "warmup_losses"}, 1)


@pytest.mark.parametrize("existing", ["report", "diagnostic"])
def test_comparison_refuses_occupied_paths_before_computing(tmp_path, monkeypatch, existing):
    output = tmp_path / existing
    output.write_text("prior work")
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--report", str(tmp_path / "report"), "--diagnostic", str(tmp_path / "diagnostic")],
    )
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2
    with pytest.raises(FileExistsError):
        compare.write_new(output, {"replacement": True})
    assert output.read_text() == "prior work"


def test_rejected_final_pair_never_publishes_speed(tmp_path, monkeypatch, capsys):
    report, diagnostic = tmp_path / "accepted.json", tmp_path / "rejected.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--report",
            str(report),
            "--diagnostic",
            str(diagnostic),
            "--warmup",
            "1",
            "--steps",
            "1",
            "--repeats",
            "2",
            "--workers",
            "2",
        ],
    )
    native = [dict(event="step", elapsed=i, tokens=8, loss=0.75, committed=i == 3) for i in range(1, 4)]
    native.append(dict(event="done", peak_rss_bytes=1, peak_cuda_bytes=0))
    out = "\n".join(json.dumps(e) for e in native)
    monkeypatch.setattr(compare.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=out))
    losses = iter([0.75, 0.25])

    def run_ddp(*args):
        return dict(
            steps=1,
            seconds=0.5,
            samples=4,
            tokens=8,
            warmup=1,
            global_batch=4,
            losses=[next(losses)],
            warmup_losses=[0.75],
            tokens_per_second=16,
            final_loss=0.75,
        )

    monkeypatch.setattr(compare, "run_ddp", run_ddp)
    with pytest.raises(RuntimeError, match="trial 2"):
        compare.main()
    logged = capsys.readouterr().out
    assert logged.strip() == "Verified pair 1 of 2"
    assert not report.exists()
    assert json.loads(diagnostic.read_text())["mismatched_steps"] == [2]


def test_network_ticket_spec_matches_supervised_quality_study():
    ddp, local = (
        _spec({"cluster": {}, "train": {}}, ["a", "b"], name, "trial", pretrained=True)
        for name in ("ddp", "diloco")
    )
    assert ddp["cluster"] == local["cluster"]
    assert ddp["cluster"]["micro_batch"] == 2 and ddp["cluster"]["global_batch"] == 4
    t = ddp["train"]
    assert (t["lr"], t["max_length"], t["lora_rank"], t["lora_alpha"]) == (0.0005, 96, 8, 16)
    assert t["targets"] == ["q_proj", "v_proj"] and t["seed"] == 42
    assert local["train"]["local_steps"] == 4
    assert {"strategy", "local_steps", "outer_lr", "outer_momentum", "output"} == {
        k for k, v in local["train"].items() if t.get(k) != v
    }


def test_trl_baselines_cannot_exchange_labels():
    common = dict(
        steps=1,
        warmup=1,
        updates=2,
        global_batch=4,
        samples=4,
        tokens=8,
        final_loss=0.5,
        losses=[0.5],
        warmup_losses=[1.0],
        seconds=1,
        peak_rss_bytes=50,
    )
    for name, loss in [("trl", "trl"), ("trl-shared", "hematrain")]:
        rows = [dict(common, rank=rank, loss_implementation=loss) for rank in range(2)]
        assert compare.aggregate_ranks(rows, name)["loss_implementation"] == loss
        for changed in [dict(loss_implementation="unknown"), dict(updates=1)]:
            with pytest.raises(RuntimeError, match="TRL updates"):
                compare.aggregate_ranks([rows[0], dict(rows[1], **changed)], name)

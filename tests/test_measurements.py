"""Benchmark guardrails are release criteria, even on hosts without TRL."""

import json
import sys

import pytest

from benchmarks import compare
from benchmarks.compare import validate_pair
from benchmarks.network import _spec
from benchmarks.pretrained import records
from hematrain import __version__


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
    native = [
        dict(
            event="ready",
            step=0,
            world=2,
            global_batch=4,
            mode="sft",
            runtime=__version__,
            device="cpu",
            backend="gloo",
            accelerator=None,
            dtype="float32",
            workload="fixed",
            trainable=32,
            total=128,
            strategy="ddp",
            gradient_compression="none",
        )
    ]
    native.extend(
        dict(
            event="step",
            step=i,
            elapsed=i,
            tokens=8,
            loss=0.75,
            committed=i == 3,
            attempt=0,
            world=2,
            checkpoint_requested=i == 3,
        )
        for i in range(1, 4)
    )
    native.append(dict(event="done", step=3, resumed_from=0, peak_rss_bytes=1, peak_cuda_bytes=0))
    native.insert(-1, dict(event="benchmark", world=2, warmup=1, steps=1, seconds=1.2))
    monkeypatch.setattr(compare, "launch_native", lambda *a, **kw: native)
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


def test_invalid_synchronized_windows():
    from hematrain.config import Train

    job = dict(data="data", output="output", steps=5, checkpoint_every=5)
    a = Train.parse(job)
    b = Train.parse(dict(job, benchmark_warmup=2))
    assert "benchmark_warmup" not in a.identity()
    assert a.identity() != b.identity()
    for overrides in (
        dict(benchmark_warmup=False),
        dict(benchmark_warmup=4),
        dict(benchmark_warmup=1, checkpoint_every=4),
        dict(benchmark_warmup=1, strategy="diloco", local_steps=2, steps=6, checkpoint_every=6),
    ):
        with pytest.raises(ValueError, match="benchmark"):
            Train.parse(job | overrides)


def test_crossover_has_an_explicit_private_rendezvous_or_uses_local_spawn():
    from benchmarks.crossover import peer_plan

    assert peer_plan(None, None, None) is None
    peers = ["10.1.2.3", "10.2.3.4"]
    assert peer_plan(peers, 1, 12345) == {
        "nodes": [{"address": ip} for ip in peers],
        "workers": 1,
        "world": 2,
        "port": 12345,
    }
    for invalid in (
        (None, 0, 12345),
        (peers, None, 12345),
        (peers, 1, None),
        (peers, 1, 22),
        (peers, 0, 65536),
        (peers, 2, 12345),
        ([peers[0]] * 2, 0, 12345),
        (["127.0.0.1", peers[1]], 0, 12345),
        ([peers[0], "192.0.2.3"], 1, 12345),
        ([peers[0], "workstation"], 1, 12345),
    ):
        with pytest.raises(ValueError):
            peer_plan(*invalid)


def test_crossover_detects_worker_drift_under_one_version(tmp_path):
    from benchmarks.crossover import worker_source_digest

    for name in ("training.py", "prefix.py", "distributed.py"):
        (tmp_path / name).write_text("# same version")
    before = worker_source_digest(tmp_path)
    (tmp_path / "ignored.log").write_text("test")
    assert worker_source_digest(tmp_path) == before
    (tmp_path / "training.py").write_text("# updated")
    assert worker_source_digest(tmp_path) != before
    (tmp_path / "prefix.py").unlink()
    with pytest.raises(ValueError, match="requires installed"):
        worker_source_digest(tmp_path)


def test_crossover_cuda_needs_private_pair_and_matching_math(monkeypatch):
    from types import SimpleNamespace

    import torch

    from benchmarks.crossover import accelerator_info, check_device, peer_plan

    with pytest.raises(ValueError, match="two Linux peers"):
        check_device("cuda", "float32", None)
    with pytest.raises(ValueError, match="bfloat16"):
        check_device("cpu", "bfloat16", None)
    check_device("cuda", "bfloat16", peer_plan(["192.168.10.10", "192.168.10.11"], 0, 29332))
    assert accelerator_info(torch.device("cpu")) is None
    props = SimpleNamespace(name="test", total_memory=1024, major=9, minor=1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 27, 3))
    monkeypatch.setenv("NCCL_NET", "Socket")
    info = accelerator_info(torch.device("cuda", 0))
    assert info["requested_network"] == "Socket"
    assert info["compute_capability"] == [9, 1]
    assert info["nccl"] == [2, 27, 3]
    assert info["total_bytes"] == 1024
    assert json.loads(json.dumps(info)) == info


def test_linux_receipts_match_emulated_worker_and_arm_launcher(monkeypatch):
    from benchmarks import report

    filename = "hematrain-0.1.0rc2-py3-none-any.whl"
    lab = {"worker_sha256": "b" * 64, "launcher_sha256": "c" * 64}
    inputs = {
        "rc2/linux-retention": lab,
        "rc2/linux-x64": {"worker": filename, filename + "_sha256": lab["worker_sha256"]},
    }
    monkeypatch.setattr(report, "read", inputs.__getitem__)
    report.check_lab_build(lab, "lab")
    for key in lab:
        with pytest.raises(ValueError, match="inconsistent benchmark"):
            report.check_lab_build({**lab, key: "d" * 64}, "lab")


def test_peer_ranks_on_one_kernel_are_not_two_hosts():
    from benchmarks.crossover import check_peer_digests

    check_peer_digests(["0" * 64, "a" * 64])
    for invalid in ([], ["a" * 64] * 2, ["b" * 63, "a" * 64], ["?" * 64, "b" * 64]):
        with pytest.raises(ValueError, match="boot IDs"):
            check_peer_digests(invalid)


def test_interleaving_excludes_warmup_and_uses_all_timed_steps():
    from benchmarks.crossover import summarize

    entries = [(8, 1.0, 100), (8, 0.8, 1), (8, 0.7, 3)]
    report = summarize(entries, 4, 1)
    assert report["seconds"] == 4 and report["tokens_per_second"] == 4
    assert report["losses"] == [0.8, 0.7] and report["warmup_losses"] == [1.0]
    with pytest.raises(ValueError):
        summarize(entries, 8, 1)


def test_crossover_verifies_target_counts_with_variable_response_lengths():
    from benchmarks.crossover import summarize

    rows = [(65, 0.8, 2.0), (64, 0.7, 3.0), (68, 0.6, 3.25)]
    checked = summarize(rows, 8, 1, expected=[65, 64, 68])
    assert checked["tokens"] == 132 and checked["step_seconds"] == [3.0, 3.25]
    with pytest.raises(ValueError, match="workload"):
        summarize(rows, 8, 1, expected=[65, 68, 64])
    with pytest.raises(ValueError, match="workload"):
        summarize(rows, 8, 1)


def test_launcher_timeout_and_clean_exit():
    import os
    import subprocess

    env = dict(os.environ)
    result = compare.launch_native(
        [sys.executable, "-c", """print('{"event":"step"}')"""], env=env, timeout=5
    )
    assert result == [{"event": "step"}]
    with pytest.raises(subprocess.TimeoutExpired):
        compare.launch_native(
            [sys.executable, "-c", "import time; time.sleep(15)"], env=env, timeout=0.1
        )


def test_legacy_audit_matches_the_actual_ordered_rank_digests():
    import hashlib

    from benchmarks.actions import verify

    values = ["10" * 32, "20" * 32]
    combined = hashlib.sha256(bytes.fromhex("".join(values))).hexdigest()
    proof = dict(
        previous_version="v",
        initial_adapter_sha256="a",
        dataset_sha256="b",
        rank_sha256=values,
        losses=[0.25, 0.1],
        tokens=[20, 19],
    )
    reports = dict(
        environment=dict(previous_version="v", initial_adapter_sha256="a", dataset={"sha256": "b"}),
        runs=dict(
            hematrain=[dict(action_sha256=combined)],
            previous=[dict(warmup_losses=[0.25], losses=[0.1], rollout_trace=[[20, 0, 1], [19, 0, 1]])],
        ),
    )
    assert verify(proof, reports) == combined
    for bad in (dict(rank_sha256=values[::-1]), dict(losses=[0.25, 0.11]), dict(tokens=[19, 20])):
        with pytest.raises(ValueError, match="sampled actions"):
            verify(proof | bad, reports)


def test_workflow_requires_matching_weights_and_quality_and_counts():
    from benchmarks.pipeline import ARMS, SEEDS, compact, order_for, validate
    from benchmarks.pretrained import MODEL, REVISION
    from benchmarks.report import read

    grades = read("rc2/banking")
    proof = dict(
        snapshot=MODEL,
        revision=REVISION,
        versions=["0.1.0rc1", "0.1.0rc2"],
        splits=grades[0]["dataset"]["sha256"],
        pairs=[],
    )
    for i, seed in enumerate(SEEDS):
        baseline = next(r for r in grades if r["seed"] == seed)
        row = {"seed": seed, "order": order_for(i)}
        for k, (sft, rl) in ARMS.items():
            row[k] = dict(
                wall_seconds=3,
                sft=compact(dict(baseline[sft], launch_seconds=1)),
                grpo=compact(dict(baseline[rl], launch_seconds=1)),
            )
        proof["pairs"].append(row)
    assert validate(proof, grades)["total_median"] == 1
    stage = proof["pairs"][-1]["current"]["sft"]
    for field, value in [
        ("tokens", 1),
        ("export", "wrong"),
        ("nll", 0),
        ("exact", 1),
        ("outcomes_sha256", "changed"),
    ]:
        saved = stage[field]
        stage[field] = value
        with pytest.raises(ValueError, match="unmatched"):
            validate(proof, grades)
        stage[field] = saved
    proof["pairs"][-1]["order"].reverse()
    with pytest.raises(ValueError, match="order"):
        validate(proof, grades)


def test_only_batched_grading_can_tolerate_bounded_nll_drift():
    from benchmarks.pipeline import matches

    original = {"nll": 0.17, "outcomes_sha256": "exact", "export": "weights"}
    rounded = original | {"nll": 0.170001}
    assert matches(rounded, original, nll="nll", batch_size=16)
    assert not matches(rounded, original, nll="nll", batch_size=1)
    assert not matches(original, original, nll="nll", batch_size=8)
    for change in (
        {"nll": 0.170011},
        {"nll": float("nan")},
        {"export": "new"},
        {"outcomes_sha256": "other"},
    ):
        assert not matches(rounded | change, original, nll="nll", batch_size=16)


def test_workflow_keeps_inputs_fixed_across_both_releases(tmp_path, monkeypatch):
    from benchmarks import pipeline
    from benchmarks.report import read

    sample = read("rc2/banking")[0]
    pipeline.stage_inputs(tmp_path, ("first\n", "second\n", "held-out\n"))
    files = [tmp_path / d / "train.jsonl" for d in ("sft-data", "policy-data")]

    def inputs():
        # Ignore filesystem bookkeeping such as provenance and access time.
        return [(s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size) for s in map(lambda p: p.stat(), files)]

    identities = inputs()
    seen = []

    def train(job, launcher, model, stage, seed, steps, *, data_root, **opts):
        seen.append((job, data_root, stage))
        assert data_root == tmp_path and data_root != job
        assert job.is_dir() and opts["eval_batch_size"] == 16
        return job / "adapter", dict(sample[stage], launch_seconds=1.0)

    monkeypatch.setattr(pipeline, "run", train)
    for key in ("current", "previous"):
        pipeline.run_arm(tmp_path, tmp_path / key, key, 42, None, None, None, [], 16)
    assert [r[2] for r in seen] == ["shared", "grpo_shared", "ddp", "grpo"]
    assert identities == inputs()
    with pytest.raises(FileExistsError):
        pipeline.stage_inputs(tmp_path, ("overwrite", "overwrite", "unused"))
    assert [p.read_text() for p in files] == ["first\n", "second\n"]

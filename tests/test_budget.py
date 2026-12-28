from collections import Counter
from itertools import pairwise

import pytest

from benchmarks import budget, report


def test_every_arm_has_every_position_and_predecessor_twice():
    arms = set(budget.ARMS)
    assert budget.ORDERS == ("ABDC", "BCAD", "CDBA", "DACB") * 2
    assert set(budget.SEEDS) == set(range(48, 56))
    for i in range(4):
        assert Counter(o[i] for o in budget.ORDERS) == dict.fromkeys(arms, 2)
    adj = Counter(pair for order in budget.ORDERS for pair in pairwise(order))
    assert adj == {(a, b): 2 for a in arms for b in arms if a != b}


@pytest.mark.parametrize(
    ("seconds", "official", "balanced", "met"),
    [
        (2.0, 80, 0.5, False),
        (1.99, 80, 0.5, True),
        (1.99, 79, 0.65, False),
        (1.99, 100, 0.4999999, False),
    ],
)
def test_same_time_is_not_a_win_and_both_scores_must_hold(seconds, official, balanced, met):
    reference = dict(seconds=2, official=80, balanced=0.5)
    candidate = dict(seconds=seconds, official=official, balanced=balanced)
    assert budget.dominates(candidate, reference) is met


def test_launch_keeps_child_output_even_if_worker_exits_early():
    import os
    import subprocess
    import sys

    with pytest.raises(subprocess.CalledProcessError) as failed:
        budget.launch_native(
            [sys.executable, "-c", "print('partial record'); raise SystemExit(7)"],
            env=os.environ.copy(),
            timeout=20,
        )
    assert failed.value.returncode == 7
    assert failed.value.output == "partial record\n"


def test_every_question_uses_the_same_grading_precision(tmp_path, monkeypatch):
    calls = []

    def evaluate(model, path, *, held_out, batch_size, double_weights):
        calls.append((held_out, batch_size, double_weights))
        return len(held_out)

    (tmp_path / "adapter_config.json").write_text(
        '{"base_model_name_or_path":"base","target_modules":["q","v"]}'
    )
    (tmp_path / "adapter_model.safetensors").write_bytes(b"example")
    monkeypatch.setattr(budget, "evaluate", evaluate)
    from types import SimpleNamespace

    budget.grade(SimpleNamespace(model="model"), tmp_path, ["official"], ["other"])
    assert calls == [(["official"], 16, True), (["other"], 16, True)]


@pytest.fixture
def receipt(monkeypatch):
    read = report.read
    key = "rc2/budget"
    raw = read(key)
    monkeypatch.setattr(report, "read", lambda source: raw if source == key else read(source))
    return raw


def test_budget_binds_fixed_parent_all_launches_and_every_rank(receipt):
    result = report.policy_budget()
    assert len(result["rows"]) == 8 and set(result["medians"]) == set("ABCD")
    receipt["trials"][-1]["D"]["ranks"][0]["trace"][-1]["prompts"].reverse()
    with pytest.raises(ValueError, match="TRL prompt assignment"):
        report.policy_budget()


def test_budget_requires_all_seeds(receipt):
    receipt["trials"].pop()
    with pytest.raises(ValueError, match="budget seeds"):
        report.policy_budget()


def test_budget_requires_all_native_saves(receipt):
    receipt["trials"][-1]["C"]["checkpoints"].pop()
    with pytest.raises(ValueError, match="native saves"):
        report.policy_budget()


def test_budget_checks_last_epoch(receipt):
    receipt["trials"][-1]["C"]["steps"][-1]["cursor"]["epoch"] = 0
    with pytest.raises(ValueError, match="native actions"):
        report.policy_budget()


def test_budget_checks_reference_config(receipt):
    receipt["trials"][-1]["B"]["config_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="TRL config"):
        report.policy_budget()


@pytest.mark.parametrize("split", ["evaluation", "reserved"])
def test_budget_rejects_changed_parent_grade(receipt, split):
    receipt["parent"][split]["target_nll"] += 0.1
    with pytest.raises(ValueError, match="rc2/budget"):
        report.policy_budget()

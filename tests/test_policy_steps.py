import json

from benchmarks.policy_steps import ARMS, order


def test_order_balances_steps_and_trials():
    for step in range(4):
        assert order(0, step) == order(1, step)[::-1]
    for trial in range(4):
        assert order(trial, 0) == order(trial, 1)[::-1]
        assert set(order(trial, 0)) == set(ARMS)


def test_timing_separates_maximum_wall_from_summed_cpu_and_excludes_warmup():
    from benchmarks.policy_steps import summarize

    def sample(worker0, worker1, warmup=False):
        return dict(
            trial=0,
            warmup=warmup,
            seconds=[dict(zip(ARMS, times, strict=True)) for times in (worker0, worker1)],
        )

    r = summarize(
        [
            sample([[100, 100], [1, 1]], [[1, 1], [1, 1]], warmup=True),
            sample([[2, 2], [8, 7]], [[1, 1], [3, 2]]),
            sample([[1, 1], [3, 1]], [[4, 2], [2, 2]]),
        ]
    )
    assert r["wall"]["ratios"] == [11 / 6]
    assert r["cpu"]["ratios"] == [12 / 6]
    assert r["wall"]["step_wins"] == 1
    assert r["cpu"]["step_wins"] == 1


def test_either_rank_can_reject_and_all_elapsed_times_are_withheld():
    from benchmarks.policy_steps import rejected, rejection

    good = {
        "rollouts": dict.fromkeys(ARMS, "same-digest"),
        "losses": {arm: [0.01, 0.01] for arm in ARMS},
        "adapter_error": {"relative_l2": 0.00001},
        "logp_gaps": {"old_logps": 0.00001, "ref_logps": 0.00002},
    }
    assert rejection(good) is None
    for delta in [
        {"rollouts": dict(zip(ARMS, ("correct", "mismatch"), strict=True))},
        {"losses": {ARMS[0]: [0.01, 0.01], ARMS[1]: [0.01, 0.01002]}},
        {"adapter_error": {"relative_l2": 0.01}},
        {"logp_gaps": {"old_logps": 0.001, "ref_logps": 0.0}},
        {"logp_gaps": {"old_logps": float("nan"), "ref_logps": 0.0}},
    ]:
        bad = good | delta
        reason = rejection(bad)
        assert reason is not None
        rows = [dict(ranks=[good, rank], seconds=[3, 4]) for rank in (good, bad)]
        evidence = rejected(rows, 1, reason)
        assert not evidence["accepted"]
        assert all(set(row) == {"ranks"} for row in evidence["records"])
        assert evidence["rank"] == 1 and evidence["reason"] == reason
        assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence


def test_early_policy_keeps_first_rejection_without_timing(monkeypatch):
    import pytest

    from benchmarks import report

    read = report.read
    key = "rc2/policy-early-rejected"
    raw = read(key)
    monkeypatch.setattr(report, "read", lambda name: raw if name == key else read(name))
    result = report.policy_control("early")
    assert result["rejected"] and result["max_loss_gap"] > 1e-5
    assert "wall" not in result and "cpu" not in result
    raw["records"][0]["seconds"] = []
    with pytest.raises(ValueError, match="policy-early"):
        report.policy_control("early")
    del raw["records"][0]["seconds"]
    raw["records"][0]["ranks"][1]["losses"][ARMS[0]][0] += 1
    with pytest.raises(ValueError, match="policy-early"):
        report.policy_control("early")
    raw["records"][0] = read(key)["records"][0]
    failed = raw["records"][-1]["ranks"][1]["losses"]
    failed[ARMS[0]] = failed[ARMS[1]]
    with pytest.raises(ValueError, match="policy-early"):
        report.policy_control("early")
    raw["records"][-1] = read(key)["records"][-1]
    raw["environment"]["adapter_sha256"] = read("rc2/policy")["environment"]["adapter_sha256"]
    with pytest.raises(ValueError, match="policy-early"):
        report.policy_control("early")


def test_probe_requires_identical_losses_and_score_gradients(monkeypatch):
    import pytest

    from benchmarks import report

    read = report.read
    key = "rc2/policy-early-probe-rejected"
    raw = read(key)
    monkeypatch.setattr(report, "read", lambda name: raw if name == key else read(name))
    result = report.policy_control("probe")
    assert result["updates"] == 64 and result["fixed_gap"] < 1e-5 < result["max_loss_gap"]
    assert "wall" not in result and "cpu" not in result
    rank = raw["records"][1]["ranks"][0]
    probe = rank["probes"][1]
    for field in ("matched_loss", "max_score_grad_gap", "ordinary_loss", "max_current_gap"):
        value = probe[field]
        probe[field] = -1
        with pytest.raises(ValueError, match="policy-early-probe"):
            report.policy_control("probe")
        probe[field] = value
    rank["rollouts"] = dict.fromkeys(ARMS, "0" * 64)
    with pytest.raises(ValueError, match="policy-early-probe"):
        report.policy_control("probe")

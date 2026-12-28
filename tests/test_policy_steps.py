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

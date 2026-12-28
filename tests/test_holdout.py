"""Keep the case-level learning check independent of training and timing."""

import csv
import hashlib
import json

import pytest

from benchmarks import holdout


def test_reserved_rows_exclude_all_prior_splits_and_preserve_class_order(tmp_path, monkeypatch):
    a, b, c, d = holdout.banking.CLASSES
    # The input file is validated by banking.load before partitioning.
    prior = ([("A", "Used for SFT")], [("B", "Policy")], [("C", "Test")])
    monkeypatch.setattr(holdout.banking, "load", lambda _: prior)
    monkeypatch.setattr(holdout, "SIZES", (2, 1, 1, 1))
    source = tmp_path / "train.csv"
    with source.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "text"])
        writer.writerows(
            [
                (a, "USED for  sft"),
                (a, "first"),
                (b, "policy"),
                (c, "test "),
                (d, "d"),
                (a, "second"),
                (b, "b"),
                (c, "c"),
                ("other", "extra"),
            ]
        )
    expected = [
        holdout._record(2, code, text)
        for code, text in zip("AABCD", ["first", "second", "b", "c", "d"], strict=True)
    ]
    digest = hashlib.sha256("".join(json.dumps(x) + "\n" for x in expected).encode()).hexdigest()
    monkeypatch.setattr(holdout, "SHA", digest)
    assert holdout.reserved(tmp_path) == expected
    source.write_text(source.read_text().replace("second", "First"))
    with pytest.raises(ValueError, match="duplicate"):
        holdout.reserved(tmp_path)


def test_fixes_require_eos_and_each_class_has_equal_weight(monkeypatch):
    monkeypatch.setattr(holdout, "SIZES", (2, 1, 1, 1))
    grade = dict(
        tickets=5,
        checked_generations=5,
        outcomes=[2, 2, 0, 1, 2],
        exact_with_eos=3,
        correct_code=4,
        target_nll=0.3,
    )
    result = holdout.metrics(grade, [0, 1, 2, 2, 2])
    assert result["balanced"] == 0.5
    assert result["fixes"] == result["losses"] == 2
    grade["checked_generations"] -= 1
    with pytest.raises(ValueError, match="greedy"):
        holdout.metrics(grade, [2] * 5)


@pytest.mark.parametrize(
    "wins,low,loss,eligible",
    [
        (5, 0.65, 0.23, True),
        (5, 0.1, 0.23, False),
        (4, 0.65, 0.23, False),
        (6, 0.65, 0.25, False),
    ],
)
def test_direction_requires_five_seeds_and_both_averages(wins, low, loss, eligible):
    start = dict(balanced=0.7, nll=0.25)
    rows = [dict(exact=1, balanced=0.72 if i < wins else low, nll=loss) for i in range(6)]
    assert holdout.direction(start, rows)["consistent"] is eligible

"""GRPO workflow controls must preserve the deployed stream's rank assignment."""

import json

import pytest

from benchmarks import budget, online
from hematrain.config import Train
from hematrain.data import BatchStream, JsonlDataset


class Tokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    bos_token = "^"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [int(text) + 3]

    def __call__(self, prompt):
        assert prompt.startswith("^")
        return {"input_ids": [1, int(prompt[1:]) + 3]}


@pytest.mark.parametrize(("seeds", "epochs"), [(online.SEEDS, 1), (budget.SEEDS, 4)])
def test_online_inputs_match_the_real_rank_batches(tmp_path, monkeypatch, seeds, epochs):
    data = tmp_path / "train.jsonl"
    data.write_text(
        "".join(json.dumps(dict(prompt=str(i), answer=f"ticket{i}")) + "\n" for i in range(32))
    )
    monkeypatch.setattr(online, "SHARD", online.digest(data))
    tokenizer = Tokenizer()
    with JsonlDataset(tmp_path, ["train.jsonl"]) as dataset:
        for seed in seeds:
            settings = dict(online.settings(seed, False), steps=8 * epochs)
            cfg = Train(data=str(tmp_path), output="out", **settings)
            rows = online.ordered_rows(cfg, tokenizer)
            assert len(rows) == 32 * epochs
            for start in range(0, len(rows), 32):
                assert sorted(r["index"] for r in rows[start : start + 32]) == list(range(32))
            stream = BatchStream(
                dataset, tokenizer, mode="grpo", seed=seed, batch_size=2, max_length=96, prefetch=0
            )
            for rank in range(2):
                batches = [
                    b
                    for epoch in range(epochs)
                    for b in stream.batches(epoch=epoch, rank=rank, world_size=2, drop_last=True)
                ]
                assert len(batches) == cfg.steps
                for step, b in enumerate(batches):
                    start = 4 * step + 2 * rank
                    part = rows[start : start + 2]
                    assert b["answers"] == [r["answer"] for r in part]
                    assert b["input_ids"].tolist() == [tokenizer(r["prompt"])["input_ids"] for r in part]
    data.write_text("{}")
    with pytest.raises(ValueError, match="rollout split"):
        online.ordered_rows(cfg, tokenizer)


def test_out_of_scope_online_paths_and_seeds_are_never_used():
    for seed, run_id in ((0, "a" * 32), (42, "../"), (42, "f" * 31 + "$")):
        with pytest.raises(ValueError, match="trial"):
            online.trial(seed, True, run_id)
    ht, trl = (online.trial(42, flag, "b" * 32) for flag in (True, False))
    assert ht.pop("output") != trl.pop("output")
    assert ht.pop("prefix_sharing") and not trl.pop("prefix_sharing")
    assert ht == trl
    for steps in (48, 144):
        for native in (True, False):
            job = online.trial(42, native, "a" * 32, steps)
            assert job["adapter"] == online.PARENTS[steps]
            assert job["steps"] == 8


def test_online_workflow_admits_time_only_after_every_grade_and_prompt():
    from benchmarks.report import read

    raw = read("rc2/vm-online")
    for t in raw["trials"]:
        for arm in online.ARMS:
            t[arm]["evaluation"].update(
                outcomes=[2] * 144 + [0] * 16,
                exact_with_eos=144,
                correct_code=144,
            )
    assert len(online.summarize(raw)["paired"]) == 6
    raw["trials"][-1]["trl"]["evaluation"].update(
        outcomes=[2] * 143 + [0] * 17,
        exact_with_eos=143,
        correct_code=143,
    )
    assert not online.summarize(raw)["paired"]
    assert online.summarize(raw)["median"] is None
    row = raw["trials"][0]["trl"]["ranks"][1]
    row["trace"][1]["prompts"].reverse()
    with pytest.raises(ValueError, match="prompt assignment"):
        online.summarize(raw)
    row["trace"][1]["prompts"].reverse()
    row["checkpoints"].pop()
    with pytest.raises(ValueError, match="checkpoints"):
        online.summarize(raw)


def test_full_loop_report_validates_both_raw_ranks_and_native_boot(monkeypatch):
    from benchmarks import report

    key = "rc2/vm-ddp-4"
    read = report.read
    raw = read(key)
    monkeypatch.setattr(report, "read", lambda name: raw if name == key else read(name))
    assert report.guest_reference("ddp", 4)["file"] == key
    boots = raw["runs"]["hematrain"][0]["boot_digests"]
    boots.reverse()
    with pytest.raises(ValueError, match="vm-ddp"):
        report.guest_reference("ddp", 4)
    boots.reverse()
    raw["ranks"][0][1]["tokens"] -= 1
    with pytest.raises(RuntimeError, match="ranks disagree"):
        report.guest_reference("ddp", 4)

"""GRPO workflow controls must preserve the deployed stream's rank assignment."""

import json

import pytest

from benchmarks import online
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


def test_online_inputs_match_the_real_rank_batches(tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    data.write_text(
        "".join(json.dumps(dict(prompt=str(i), answer=f"ticket{i}")) + "\n" for i in range(32))
    )
    monkeypatch.setattr(online, "SHARD", online.digest(data))
    tokenizer = Tokenizer()
    with JsonlDataset(tmp_path, ["train.jsonl"]) as dataset:
        for seed in online.SEEDS:
            cfg = Train(data=str(tmp_path), output="out", **online.settings(seed, False))
            rows = online.ordered_rows(cfg, tokenizer)
            assert sorted(r["index"] for r in rows) == list(range(32))
            stream = BatchStream(
                dataset, tokenizer, mode="grpo", seed=seed, batch_size=2, max_length=96, prefetch=0
            )
            for rank in range(2):
                batches = list(stream.batches(epoch=0, rank=rank, world_size=2, drop_last=True))
                assert len(batches) == 8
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

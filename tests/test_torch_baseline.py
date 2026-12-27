"""Focused checks for the plain PyTorch paired reference."""

from types import SimpleNamespace

import pytest

from benchmarks.compare import aggregate_ranks, validate_pair
from benchmarks.torch_baseline import batch_groups, target_loss


def test_rank_groups_drop_tail_and_advance_epoch():
    class Stream:
        dataset = range(10)

        def batches(self, *, epoch, rank, world_size, drop_last):
            assert world_size == 2 and drop_last
            for i in range(0, 10 - 1, 4):
                yield (epoch, tuple(range(i + rank, i + 4, world_size)))

    for rank in (0, 1):
        groups = batch_groups(Stream(), rank=rank, world=2, global_batch=8, micro_batch=2)
        try:
            assert next(groups) == [(0, (rank, rank + 2)), (0, (rank + 4, rank + 6))]
            assert next(groups) == [(1, (rank, rank + 2)), (1, (rank + 4, rank + 6))]
        finally:
            groups.close()
    with pytest.raises(ValueError, match="positive multiple"):
        next(batch_groups(Stream(), rank=0, world=2, global_batch=3, micro_batch=2))


def test_selected_head_matches_full_masked_cross_entropy():
    import torch
    import torch.nn.functional as F

    class Model:
        module = SimpleNamespace(config=SimpleNamespace(model_type="llama"))

        def __init__(self):
            self.logits = torch.randn(2, 5, 7, requires_grad=True)
            self.positions = None

        def __call__(self, *, input_ids, attention_mask, use_cache, logits_to_keep):
            assert not use_cache
            self.positions = logits_to_keep
            return SimpleNamespace(logits=self.logits[:, :, :][logits_to_keep])

    model = Model()
    labels = torch.tensor([[-100, -100, 2, 3, -100], [-100, 1, -100, 5, 6]])
    batch = {
        "input_ids": torch.ones_like(labels),
        "attention_mask": torch.ones_like(labels),
        "labels": labels,
    }
    selected = target_loss(model, batch)
    full = F.cross_entropy(
        model.logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), reduction="sum"
    )
    assert model.positions.tolist() == [
        [False, True, True, False, False],
        [True, False, True, True, False],
    ]
    torch.testing.assert_close(selected, full)
    selected_grad = torch.autograd.grad(selected, model.logits, retain_graph=True)[0]
    full_grad = torch.autograd.grad(full, model.logits)[0]
    torch.testing.assert_close(selected_grad, full_grad)


def test_rank_aggregation_and_pair_validation(tmp_path):
    common = dict(
        steps=2,
        warmup=8,
        global_batch=4,
        samples=8,
        tokens=16,
        final_loss=0.9,
        losses=[1.0, 0.9],
        warmup_losses=[1.2] * 8,
    )
    ranks = [
        dict(common, rank=0, seconds=2.0, peak_rss_bytes=100),
        dict(common, rank=1, seconds=3.0, peak_rss_bytes=80),
    ]
    result = aggregate_ranks(ranks, "torch")
    assert result["seconds"] == 3.0
    assert result["peak_rss_bytes"] == 100
    assert result["rank_peak_rss_bytes"] == [100, 80]
    assert result["tokens_per_second"] == 16 / 3
    validate_pair(common, result, 1, baseline="torch")
    with pytest.raises(RuntimeError, match="ranks disagree"):
        aggregate_ranks([ranks[0], dict(ranks[1], tokens=15)], "torch")
    with pytest.raises(RuntimeError, match="ranks disagree"):
        aggregate_ranks([ranks[0], dict(ranks[1], losses=[1.1, 0.9])], "torch")
    with pytest.raises(RuntimeError, match="ranks disagree"):
        aggregate_ranks([ranks[0], dict(ranks[1], warmup_losses=[1.1] * 8)], "torch")
    diagnostic = tmp_path / "failure.json"
    with pytest.raises(RuntimeError, match="step 9"):
        validate_pair(common, dict(result, losses=[1.01, 0.9]), 1, diagnostic, baseline="torch")
    import json

    report = json.loads(diagnostic.read_text())
    assert report["torch"] == [1.01, 0.9] and "trl" not in report
    with pytest.raises(RuntimeError, match="step 1"):
        validate_pair(common, dict(result, warmup_losses=[1.1] * 8), 1, baseline="torch")


@pytest.mark.parametrize(
    "fault", [{"partitions": [1]}, {"skipped_steps": 1}, {"zero_stage": 1}, {"updates": 9}]
)
def test_zero2_must_partition_and_take_every_step(fault):
    common = dict(
        steps=2,
        warmup=8,
        global_batch=4,
        samples=8,
        tokens=16,
        final_loss=0.9,
        losses=[1.0, 0.9],
        warmup_losses=[1.2] * 8,
        seconds=3.0,
        peak_rss_bytes=100,
        partitions=[2],
        zero_stage=2,
        skipped_steps=0,
        updates=10,
    )
    ranks = [dict(common, rank=r) for r in (0, 1)]
    assert aggregate_ranks(ranks, "deepspeed")["partitions"] == [2]
    ranks[1].update(fault)
    with pytest.raises(RuntimeError, match="ZeRO-2"):
        aggregate_ranks(ranks, "deepspeed")

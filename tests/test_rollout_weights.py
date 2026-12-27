"""Exercise decode retention with real FSDP2 collectives on two CPU ranks."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from hematrain.config import Train
from hematrain.grpo import make_rollout
from hematrain.rollout_weights import plan_retention, retain_for_decode


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.fail = False

    def forward(self, x):
        x = self.linear(x).tanh()
        if self.fail:
            raise ValueError("injected forward failure")
        return x


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(8, 16)

    def forward(self, ids, mask):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, tokens, *, skip_special_tokens):
        return " ".join(map(str, tokens))


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        torch.manual_seed(123)
        model = Policy()
        mesh = init_device_mesh("cpu", (2,))
        for block in model.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, reshard_after_forward=True)
        ids = torch.tensor([[1, 3 + rank, 5]])
        mask = torch.ones_like(ids)

        def rollout():
            return make_rollout(
                model,
                ids,
                mask,
                ["5"],
                Tokenizer(),
                num_generations=2,
                max_new_tokens=4,
                generator=torch.Generator().manual_seed(100 + rank),
            )

        # Count actual calls to the collective used by PyTorch's default FSDP2
        # all-gather, excluding initialization, gradient reduction and checks.
        gather = dist.all_gather_single
        counts = []

        def counted(*args, **kwargs):
            source = args[1] if len(args) > 1 else kwargs["input_tensor"]
            counts.append(source.numel() * source.element_size())
            return gather(*args, **kwargs)

        with patch.object(dist, "all_gather_single", counted):
            baseline = rollout()
        baseline_count = len(counts)
        assert all(isinstance(p, DTensor) for p in model.parameters())
        model(ids, mask).sum().backward()
        baseline_grads = [p.grad.to_local().clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)

        baseline_bytes = sum(counts)
        assert baseline_count == 12 and baseline_bytes == 3328
        with pytest.raises(ValueError, match="cannot fit"):
            plan_retention(model, 287)

        for budget, kept in (
            (288, (1,)),  # exactly one block
            (576, (1, 2)),
            (1088, (0,)),  # only the root
            (1376, (0, 1)),
            (0, (0, 1, 2)),  # unbounded
        ):
            plan = plan_retention(model, budget)
            assert plan.sizes == (1088, 288, 288)
            assert plan.selected == kept
            counts.clear()
            with patch.object(dist, "all_gather_single", counted), retain_for_decode(model, plan):
                retained = rollout()
                assert not torch.is_grad_enabled()
                resident = sum(
                    p.numel() * p.element_size()
                    for p in model.parameters()
                    if not isinstance(p, DTensor)
                )
                assert resident == plan.retained_bytes
                assert not budget or resident <= budget
            # Three decode calls after prefill, one shard per rank.
            assert len(counts) == baseline_count - 3 * len(kept)
            assert sum(counts) == baseline_bytes - 3 * resident // 2
            for name in (
                "input_ids",
                "attention_mask",
                "completion_mask",
                "old_logps",
                "advantages",
                "rewards",
            ):
                torch.testing.assert_close(
                    getattr(retained, name), getattr(baseline, name), rtol=0, atol=0
                )
            assert retained.texts == baseline.texts
            assert all(isinstance(p, DTensor) for p in model.parameters())
            model(ids, mask).sum().backward()
            for p, expected in zip(model.parameters(), baseline_grads, strict=True):
                torch.testing.assert_close(p.grad.to_local(), expected, rtol=0, atol=0)
            model.zero_grad(set_to_none=True)

        # A sharded weight change after exit must be observed on the next
        # rollout, and normal forwards must reshard again after each call.
        with torch.no_grad():
            model.head.bias.mul_(2)
            expected = model(ids, mask)
            assert all(isinstance(p, DTensor) for p in model.parameters())
        with retain_for_decode(model):
            actual = model(ids, mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert all(isinstance(p, DTensor) for p in model.parameters())

        # Fail inside an FSDP unit after its pre-forward hook, then verify
        # cleanup and a fresh trainable iteration.
        for budget in (0, 288, 576, 1088):
            model.blocks[1].fail = True
            with pytest.raises(ValueError, match="injected forward failure"):
                with retain_for_decode(model, plan_retention(model, budget)):
                    model(ids, mask)
            model.blocks[1].fail = False
            assert all(isinstance(p, DTensor) for p in model.parameters())
            model(ids, mask).sum().backward()
            assert all(p.grad is not None for p in model.parameters())
            model.zero_grad(set_to_none=True)

        tied = Policy()
        tied.head.weight = tied.embed.weight
        fully_shard(tied, mesh=mesh, reshard_after_forward=True)
        plan = plan_retention(tied, 1152)
        assert plan.retained_bytes == 1152  # one embedding, two blocks and head bias
        with pytest.raises(ValueError, match="another model"), retain_for_decode(model, plan):
            pytest.fail("applied another root's plan")

        # FSDP2 retains padding across an uneven dim-0 split. Count actual
        # backing storage and the collective payload, not visible elements.
        odd = nn.Linear(5, 3)
        fully_shard(odd, mesh=mesh, reshard_after_forward=True)
        logical = (5 + 1) * 3 * 4
        padded = (5 + 1) * 4 * 4
        with pytest.raises(ValueError, match="cannot fit"):
            plan_retention(odd, logical)
        odd_plan = plan_retention(odd, padded)
        counts.clear()
        with patch.object(dist, "all_gather_single", counted), retain_for_decode(odd, odd_plan):
            odd(torch.ones(2, 5))
            storage = sum(p.untyped_storage().nbytes() for p in odd.parameters())
            assert storage == odd_plan.retained_bytes == padded
            assert counts == [padded // 2]
    finally:
        dist.destroy_process_group()


def test_two_rank_decode_retention(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "gloo-store"),), nprocs=2, join=True)


def test_budget_is_opt_in_and_in_checkpoint_identity():
    raw = dict(data="data", output="run", steps=1, strategy="hsdp", mode="grpo")
    with pytest.raises(ValueError, match="requires retain"):
        Train.parse({**raw, "rollout_weight_budget_mib": 1})
    raw.update(retain_rollout_weights=True)
    assert "rollout_weight_budget_mib" not in Train.parse(raw).identity()
    assert (
        Train.parse({**raw, "rollout_weight_budget_mib": 16}).identity()["rollout_weight_budget_mib"]
        == 16
    )
    for bad in [-1, False, True, 2.5, "1", 1 << 31]:
        with pytest.raises(ValueError, match="rollout_weight_budget_mib"):
            Train.parse({**raw, "rollout_weight_budget_mib": bad})

"""Use a real two-rank Gloo bucket and an independent FP16 sum."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hematrain.config import Train
from hematrain.distributed import accumulate, wrap
from hematrain.network import bind_fabric


def test_compression_is_explicit_and_part_of_run_identity():
    job = {"data": "inputs", "output": "artifacts", "steps": 1}
    original = Train.parse(job).identity()
    assert "gradient_compression" not in original
    assert Train.parse({**job, "gradient_compression": "none"}).identity() == original
    fp16 = {**job, "gradient_compression": "fp16"}
    assert Train.parse(fp16).identity() == {**original, "gradient_compression": "fp16"}
    for strategy in ("fsdp", "hsdp", "diloco"):
        with pytest.raises(ValueError, match="requires strategy=ddp"):
            Train.parse({**fp16, "strategy": strategy})
    assert Train.parse({**job, "gradient_compression": "int8"}).identity() == {
        **original,
        "gradient_compression": "int8",
    }
    for value in (True, "bf16", "int4", 16, None):
        with pytest.raises(ValueError, match="gradient_compression"):
            Train.parse({**job, "gradient_compression": value})


def _check_bucket(rank, rendezvous):
    torch.set_num_threads(1)
    bind_fabric({"nodes": [{"address": "127.0.0.1"}]}, 0)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        torch.manual_seed(1)
        cfg = Train("data", "output", 3, gradient_compression="fp16")
        base = torch.nn.Linear(4, 1, bias=False)
        model = wrap(base, cfg, torch.device("cpu"), {})
        values = torch.tensor([[0.10001, 0.38, -1.017, 0.0017], [0.209, -0.38, 0.3, 0.0031]])
        for step in range(3):
            model.zero_grad(set_to_none=True)
            # Make rank-local accumulation visible before the last backward.
            first = values * (step + 1)
            second = values.roll(1, dims=1) * 0.123
            with accumulate(model, False):
                model(first[rank : rank + 1]).sum().backward()
            torch.testing.assert_close(base.weight.grad[0], first[rank], rtol=0, atol=0)
            model(second[rank : rank + 1]).sum().backward()
            local = (first + second).half().div_(2)
            expected = (local[0] + local[1]).float()
            assert base.weight.grad.dtype == torch.float32
            torch.testing.assert_close(base.weight.grad[0], expected, rtol=0, atol=0)
            assert not torch.equal(expected, (first + second).mean(0))
        # Stock PyTorch casts before dividing. An overflowing local bucket
        # must fail at clipping before AdamW can change the parameters.
        from hematrain.training import _update

        model.zero_grad(set_to_none=True)
        optimizer = torch.optim.AdamW(base.parameters(), lr=0.01)
        before = base.weight.detach().clone()
        model(torch.full((1, 4), 80000.0 if rank == 0 else 0.0)).sum().backward()
        with pytest.raises(RuntimeError, match="non-finite"):
            _update(model, optimizer, cfg.clip)
        assert torch.equal(before, base.weight)
        assert not optimizer.state
    finally:
        dist.destroy_process_group()


def test_fp16_gloo_real_bucket_matches_predivided_half_precision_sum(tmp_path):
    mp.spawn(_check_bucket, args=((tmp_path / "store").as_uri(),), nprocs=2, join=True)

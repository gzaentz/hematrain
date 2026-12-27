"""Check wire format, numerical bounds and a real asynchronous two-rank hook."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from hematrain.distributed import accumulate
from hematrain.quantized import BLOCK, _decode, _encode, attach_quantized


def _values():
    # Distinct block scales, an all-zero block, and a partial final block.
    pattern = torch.linspace(-1, 1, BLOCK)
    return torch.cat((pattern * 1e30, pattern.flip(0) * 1e-30, torch.zeros(BLOCK), pattern[:19]))


def _bound(values):
    return torch.cat(
        [torch.full_like(block, block.abs().max()) * (1 / 254 + 2e-7) for block in values.split(BLOCK)]
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_wire_round_trip_and_bound(dtype):
    values = _values() if dtype == torch.float32 else torch.linspace(-2, 3, BLOCK + 19).to(dtype)
    payload = _encode(values)
    assert payload.dtype == torch.uint8
    assert payload.numel() == values.numel() + 4 * ((values.numel() + BLOCK - 1) // BLOCK)
    assert torch.equal(payload, _encode(values))
    restored = _decode(payload, values.numel())
    assert restored.dtype == torch.float32
    assert torch.all((restored - values.float()).abs() <= _bound(values.float()))


def test_malformed_and_nonfinite_payloads_fail_closed():
    values = torch.tensor([1.0, 2.0, 3.0])
    payload = _encode(values)
    unaligned = torch.cat((torch.zeros(1, dtype=torch.uint8), payload))[1:]
    for malformed in (payload[:-1], payload.float(), payload.reshape(1, -1), unaligned):
        with pytest.raises(ValueError, match="layout"):
            _decode(malformed, len(values))
    with pytest.raises(ValueError, match="positive"):
        _decode(payload, 0)
    with pytest.raises(ValueError, match="floating"):
        _encode(torch.tensor([1, 2]))
    with pytest.raises(ValueError, match="floating"):
        _encode(torch.empty(0))
    bad_code = payload.clone()
    bad_code[-1] = 128  # -128 is reserved.
    assert torch.isnan(_decode(bad_code, len(values))).all()
    bad_scale = payload.clone()
    bad_scale[:4].view(torch.float32).fill_(-1)
    assert torch.isnan(_decode(bad_scale, len(values))).all()
    for value in (float("nan"), float("inf"), -float("inf")):
        encoded = _encode(torch.tensor([1.0, value, 2.0]))
        assert torch.isnan(_decode(encoded, 3)).all()
    with pytest.raises(TypeError, match="DistributedDataParallel"):
        attach_quantized(torch.nn.Linear(2, 1), "int8")


def test_extreme_finite_scales_remain_finite():
    largest = torch.finfo(torch.float32).max
    values = torch.cat(
        (torch.tensor([largest, -largest]).repeat(BLOCK // 2), torch.tensor([1e-40, -1e-40]))
    )
    restored = _decode(_encode(values), len(values))
    assert torch.isfinite(restored).all()
    torch.testing.assert_close(restored, values, rtol=0, atol=0)


def _check_gloo(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        values = _values()
        other = values.roll(3) * -0.75
        base = torch.nn.Linear(values.numel(), 1, bias=False)
        model = DDP(base, broadcast_buffers=False, gradient_as_bucket_view=True)
        with patch("hematrain.quantized.dist.get_world_size", return_value=3):
            with pytest.raises(ValueError, match="exactly two"):
                attach_quantized(model, "int8")
        attach_quantized(model, "int8")
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            first = values if rank == 0 else other
            with accumulate(model, False):
                model(first[None]).sum().backward()
            model(first[None] * 0.25).sum().backward()
            grad = base.weight.grad[0]
            a, b = values * 1.25, other * 1.25
            expected = a * 0.5 + b * 0.5
            limit = (_bound(a) + _bound(b)) * 0.5
            assert torch.all((grad - expected).abs() <= limit)
            peers = [torch.empty_like(grad) for _ in range(2)]
            dist.all_gather(peers, grad)
            assert torch.equal(peers[0], peers[1])
        model.zero_grad(set_to_none=True)
        invalid = torch.ones_like(values)
        if rank == 0:
            invalid[0] = float("inf")
        model(invalid[None]).sum().backward()
        assert torch.isnan(base.weight.grad).all()
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1, error_if_nonfinite=True)
        for cap in (None, 0.001):
            for codec in ("int8", "int12"):
                _check_replay(rank, cap, codec)
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_int8_exchange(tmp_path):
    mp.spawn(_check_gloo, args=((tmp_path / "store").as_uri(),), nprocs=2, join=True)


class UnevenAdapters(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(n)) for n in (257, 511, 777, 1024, 1537)]
        )
        self.reference = torch.nn.Parameter(torch.ones(13), requires_grad=False)

    def forward(self, rank, step, micro):
        return sum(
            (p * (i + 1) * torch.sin(torch.arange(p.numel()) * 0.031 + rank * 0.2 + step + micro)).sum()
            for i, p in enumerate(self.adapters)
        )


def _check_replay(rank, cap, codec):
    # The first backward is in registration order. After the rebuild, DDP
    # groups these tensors in reverse order and may use multiple buckets.
    import copy

    def create():
        model = DDP(
            UnevenAdapters(),
            forward_sync_buffers=False,
            gradient_as_bucket_view=True,
            batched_grad_copy=True,
            bucket_cap_mb=cap,
        )
        attach_quantized(model, codec)
        return model, torch.optim.AdamW(model.parameters(), lr=0.01)

    def train(model, opt, step):
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            with accumulate(model, micro == 1):
                model(rank, step, micro).backward()
        opt.step()

    active, optimizer = create()
    for step in range(2):
        train(active, optimizer, step)
    fresh, restored = create()
    fresh.load_state_dict(active.state_dict())
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    train(active, optimizer, 2)
    train(fresh, restored, 2)
    for current, replay in zip(active.parameters(), fresh.parameters(), strict=True):
        torch.testing.assert_close(current.grad, replay.grad, rtol=0, atol=0)
        torch.testing.assert_close(current, replay, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), restored.state_dict(), rtol=0, atol=0)


def test_all_signed_12_bit_codes_and_odd_tail():
    from hematrain.quantized import _pack12, _unpack12

    full = torch.arange(-2048, 2048, dtype=torch.int16)
    for codes in (full, full[1:], full[1:2], full.roll(31)):
        packed = _pack12(codes)
        assert packed.numel() == (len(codes) * 12 + 7) // 8
        assert torch.equal(_unpack12(packed, len(codes)), codes)


@pytest.mark.parametrize("bits", [8, 12])
def test_parameter_boundaries_are_independent_of_wire_order(bits):
    inputs = [
        torch.linspace(-m, m, sz) for m, sz in zip((1e-25, 1e20, 1.0), (17, 517, 259), strict=True)
    ]
    lengths = tuple(map(len, inputs))
    values = torch.cat(inputs)
    wire = _encode(values, lengths, bits)
    assert wire.numel() == (bits * len(values) + 7) // 8 + 4 * (1 + 3 + 2)
    expected = torch.cat([_decode(_encode(x, bits=bits), len(x), bits=bits) for x in inputs])
    restored = _decode(wire, len(values), lengths, bits)
    assert torch.equal(expected, restored)
    for x, y in zip(inputs, restored.split(lengths), strict=True):
        assert (x - y).abs().max() <= x.abs().max() * (0.5 / ((1 << (bits - 1)) - 1) + 2e-7)
    with pytest.raises(ValueError, match="layout"):
        _decode(wire[:-1], len(values), lengths, bits)
    values[2] = float("inf")
    assert torch.isnan(_decode(_encode(values, lengths, bits), len(values), lengths, bits)).all()

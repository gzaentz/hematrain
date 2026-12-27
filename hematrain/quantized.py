"""Two-rank DDP gradient exchange using deterministic blockwise integers.

The wire payload contains one float32 absolute maximum per block, followed by
the signed codes. Both ranks decode the same gathered payloads and
average in float32. This is lossy and has no error-feedback state.
"""

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

BLOCK = 256
BITS = {"int8": 8, "int12": 12}
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def logical_bytes(parameters, precision):
    """One packed tensor stream, excluding packet and bucket alignment."""
    sizes = [p.numel() for p in parameters]
    scales = sum((n + BLOCK - 1) // BLOCK for n in sizes)
    return 4 * scales + (sum(sizes) * BITS[precision] + 7) // 8


def _blocks(values, lengths):
    if not lengths:
        return F.pad(values, (0, (-values.numel()) % BLOCK)).reshape(-1, BLOCK)
    return torch.cat(
        [
            F.pad(chunk, (0, (-chunk.numel()) % BLOCK)).reshape(-1, BLOCK)
            for chunk in values.split(lengths)
        ]
    )


def _unpad(values, lengths, n):
    if not lengths:
        return values[:n]
    padded = [size + (-size) % BLOCK for size in lengths]
    return torch.cat([chunk[:size] for chunk, size in zip(values.split(padded), lengths, strict=True)])


def _pack12(codes):
    # Store one low byte per element, then two sign-bearing high nibbles
    # per byte. An odd tail uses the low nibble of the final byte.
    hi = (codes >> 8).to(torch.uint8) & 15
    if codes.numel() % 2:
        hi = F.pad(hi, (0, 1))
    return torch.cat((codes.to(torch.uint8), hi[::2] | (hi[1::2] << 4)))


def _unpack12(packed, n):
    halves = packed[n:]
    hi = torch.stack((halves & 15, halves >> 4), dim=1).flatten()[:n]
    words = (hi.to(torch.int16) << 8) | packed[:n]
    return (words << 4) >> 4  # sign-extend from bit 11


def _encode(tensor, lengths=(), bits=8):
    """Encode a flat gradient without synchronizing the device with the host.

    Non-finite blocks have a negative scale. This propagates failure to every
    rank through the normal collective, avoiding a rank-local exception that
    would strand peers in the collective.
    """
    if (
        tensor.ndim != 1
        or tensor.numel() == 0
        or tensor.dtype not in _DTYPES
        or tensor.layout != torch.strided
    ):
        raise ValueError("expected a flat floating-point gradient")
    values = tensor.float().contiguous()
    n = values.numel()
    blocks = _blocks(values, lengths)
    scales = blocks.abs().amax(dim=1)
    valid = torch.isfinite(scales)
    safe_scales = torch.where(valid & (scales > 0), scales, torch.ones_like(scales))
    safe_blocks = torch.where(valid[:, None], blocks, torch.zeros_like(blocks))
    # Normalize first to avoid overflow and underflow at extreme scales.
    limit = (1 << (bits - 1)) - 1
    codes = (safe_blocks / safe_scales[:, None] * limit).round().clamp_(-limit, limit)
    codes = _unpad(codes.to(torch.int8 if bits == 8 else torch.int16).reshape(-1), lengths, n)
    data = codes.view(torch.uint8) if bits == 8 else _pack12(codes)
    scales = torch.where(valid, scales, -torch.ones_like(scales)).contiguous()
    return torch.cat((scales.view(torch.uint8), data))


def _decode(payload, n, lengths=(), bits=8):
    """Decode a payload, propagating malformed numeric values as NaNs."""
    if type(n) is not int or n <= 0:
        raise ValueError("gradient length must be positive")
    blocks = sum((size + BLOCK - 1) // BLOCK for size in lengths or (n,))
    if (
        payload.dtype != torch.uint8
        or payload.ndim != 1
        or not payload.is_contiguous()
        or payload.storage_offset() % 4 != 0
        or payload.numel() != 4 * blocks + (bits * n + 7) // 8
    ):
        raise ValueError("invalid gradient payload layout")
    scales = payload[: 4 * blocks].view(torch.float32)
    data = payload[4 * blocks :]
    codes = data.view(torch.int8) if bits == 8 else _unpack12(data, n)
    limit = (1 << (bits - 1)) - 1
    invalid = (~torch.isfinite(scales) | (scales < 0)).any() | (codes < -limit).any()
    values = (codes.float() / limit) * _unpad(scales.repeat_interleave(BLOCK), lengths, n)
    return torch.where(invalid, torch.full_like(values, float("nan")), values)


def _exchange(state, bucket):
    group, bits = state
    buffer = bucket.buffer()
    if buffer.numel() == 0:
        future = torch.futures.Future()
        future.set_result(buffer)
        return future
    # DDP rebuilds its buckets in backward order. On resume it starts again
    # with registration order. Never let one parameter set another's scale.
    sizes = tuple(t.numel() for t in bucket.parameters())
    if sum(sizes) != buffer.numel():
        raise ValueError("quantization requires dense unpadded DDP buckets")
    lengths = sizes if any(size % BLOCK for size in sizes[:-1]) else ()
    payload = _encode(buffer, lengths, bits)
    gathered = [torch.empty_like(payload) for _ in range(2)]

    def average(future):
        future.value()  # Propagate a failed collective before reading the buffers.
        # Multiply before adding to keep the mean of large finite values finite.
        first = _decode(gathered[0], buffer.numel(), lengths, bits)
        second = _decode(gathered[1], buffer.numel(), lengths, bits)
        buffer.copy_(first.mul_(0.5).add_(second, alpha=0.5))
        return buffer

    return dist.all_gather(gathered, payload, group=group, async_op=True).get_future().then(average)


def attach_quantized(ddp, precision):
    """Install a stateless hook on a two-rank DDP instance before backward.

    The process group must support asynchronous uint8 all-gather and work
    futures. Each rank must use the same bucket layout. Larger groups are
    rejected because all-gather traffic scales poorly with rank count.
    """
    if not isinstance(ddp, DDP):
        raise TypeError("gradient exchange requires DistributedDataParallel")
    if dist.get_world_size(ddp.process_group) != 2:
        raise ValueError("quantized gradient exchange requires exactly two ranks")
    bits = BITS[precision]
    ddp.register_comm_hook((ddp.process_group, bits), _exchange)

"""Exact QSA block selection on a full, masked GPU row.

The packing makes every finite FP32 score sort before any lower score.
Ties favor the lowest relative block. Sort winners by block so the attention
accumulation order is independent of the TopK implementation. No host reads
of tensor values, no cap on the population of a radix bin, no row loop.
"""
from typing import Optional
import torch
import ctypes as ct
from pathlib import Path
_launch = ct.CDLL(str(Path(__file__).with_name("radix.so"))).launch
_launch.argtypes = [ct.c_void_p]*4 + [ct.c_long,ct.c_int,ct.c_int,ct.c_void_p]
_launch.restype = ct.c_int
_seen = set()


def masked_topk(
    logits: torch.Tensor, lengths: torch.Tensor, topk: int = 512,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rows, width = logits.shape
    dev = logits.device
    if not logits.is_cuda or lengths.device != dev or (
        row_starts is not None and row_starts.device != dev
    ):
        raise ValueError("QSA masked_topk expects all tensors on one GPU")
    if lengths.numel() != rows or (row_starts is not None and row_starts.numel() != rows):
        raise ValueError("expected one range per row")
    if not 0 < topk or width >= 2**31:
        raise ValueError("invalid topk or int32 column range")
    if rows == 0:
        return logits.new_empty((0, topk), dtype=torch.int32)
    # Row bounds are trusted GPU metadata. Only complete blocks are eligible.
    size = lengths.reshape(-1, 1).to(torch.int32)
    if width <= topk:
        rank = torch.arange(topk, device=dev, dtype=torch.int32)[None, :]
        return torch.where(rank < size, rank, -1)

    if topk == 512 and logits.stride(1) == 1 and logits.dtype == torch.float32:
        lens = lengths.to(torch.int32).contiguous()
        offsets = None if row_starts is None else row_starts.to(torch.int32).contiguous()
        result = logits.new_empty((rows, 512), dtype=torch.int32)
        stream = torch.cuda.current_stream(dev)
        rc = _launch(logits.data_ptr(), lens.data_ptr(), offsets.data_ptr() if offsets is not None else None,
                     result.data_ptr(), logits.stride(0), width, rows, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"QSA radix launch error {rc}")
        kind = (row_starts is not None, torch.cuda.is_current_stream_capturing())
        if kind not in _seen:
            _seen.add(kind)
            print("QSA512 radix active packed/capture", kind, rows, width, __file__, flush=True)
        return result
    col = torch.arange(width, device=dev, dtype=torch.int32)[None, :]
    if row_starts is None:
        valid = col < size
    else:
        begin = row_starts.reshape(-1, 1).to(torch.int32)
        valid = (col >= begin) & (col < begin + size)

    # Monotone signed key on non-NaN FP32 values, including +/-inf. Treat
    # signed zero equally. Put the column tie break below all 32 score bits.
    bits = logits.float().contiguous().view(torch.int32)
    bits = torch.where(bits == -2147483648, 0, bits)
    ordered = bits ^ ((bits >> 31) & 2147483647)
    keys = ordered.to(torch.int64)
    keys.bitwise_left_shift_(31).sub_(col)
    keys.masked_fill_(~valid, -9223372036854775808)
    # All valid keys rank above padding, even for valid -infinity scores.
    picked = torch.topk(keys, topk, dim=1, largest=True, sorted=True).indices.int()
    if row_starts is not None:
        picked = picked - begin
    pad = col[:, :topk] >= size
    picked.masked_fill_(pad, width)
    picked = torch.sort(picked, dim=1).values
    return picked.masked_fill_(pad, -1)

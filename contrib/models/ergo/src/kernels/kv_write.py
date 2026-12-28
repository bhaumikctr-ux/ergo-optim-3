# SPDX-License-Identifier: Apache-2.0
"""K write of a decode step into the packed FP8 pool, from inside a kernel.

A packed K slot is ``[D, 2]`` bytes: lane ``l`` of slot ``j`` is token ``2 j + l`` of the page. A decode row owns one
token, so it replaces one byte lane of one slot and keeps the other. Written as torch ops (a gather of the slot, a
select, a scatter of the slot, ``model._merge_packed_k_slots``) this made the device compiler lay the whole pool out
again around the scatter (two copies of K, 1.8 GiB each at 464,359 pages), because the kernels that read the pool want
it in its bound layout and the scatter wants another one. Here the write is a custom call like the read: it sees the
pool as it is bound and changes it in place (the compiler aliases the mutated input).

Per tile of up to 128 rows (one row per partition): gather the 2 D bytes of the row's slot as BF16 words, copy the row's
D bytes into lane ``slot & 1``, scatter the words back. The even and the odd rows go in two passes (a row of the other
parity points past the pool and is skipped by the DMA), so the two passes never touch one slot: the rows of a decode
step belong to different requests, and a request's pages are its own. A row with slot ``-1`` (padding, or a DCP rank
that does not own the token) is skipped in both passes.

The bytes are copied, not converted: ``k_new`` holds the bytes of the FP8 rows (uint8), so a ``-0`` or a NaN byte
arrives as it is.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import oob_mode

P = 128


def _kv_write_packed_k_body(K, k_new, slot, lanes):
    """Shared NKI body for ``kv_write_packed_k_*`` kernels over ``lanes`` (``(0, 1)``, ``(0,)``, or ``(1,)``)."""
    n, D = k_new.shape
    pages, half = K.shape[0], K.shape[-3]
    assert K.shape[-2] == D and K.shape[-1] == 2 and slot.shape == (n, 1), (K.shape, k_new.shape, slot.shape)
    prg, n_prg = nl.program_id(axis=0), nl.num_programs(axes=0)
    # the two cores of an LNC 2 pair take half of the rows each; a row count that does not split goes to core 0
    if n % n_prg == 0:
        lo, hi = prg * (n // n_prg), (prg + 1) * (n // n_prg)
    else:
        lo, hi = 0, (n if prg == 0 else 0)
    words = K.reshape((pages * half, 2 * D)).view(nl.bfloat16)  # one word = the two lanes of one slot's byte column
    i32 = nl.int32
    for s in range(lo, hi, P):
        t = min(P, hi - s)
        idx = nl.ndarray((t, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=slot[nl.ds(s, t), :])
        new = nl.ndarray((t, D), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.dma_copy(dst=new, src=k_new[nl.ds(s, t), :])
        row = nl.ndarray((t, 1), dtype=i32, buffer=nl.sbuf)  # slot >> 1: the word row of the slot (-1 stays -1)
        nisa.tensor_scalar(dst=row, data=idx, op0=nl.right_shift, operand0=1)
        odd = nl.ndarray((t, 1), dtype=i32, buffer=nl.sbuf)  # slot & 1: the lane
        nisa.tensor_scalar(dst=odd, data=idx, op0=nl.bitwise_and, operand0=1)
        for lane in lanes:
            # the rows of the other parity get -1 (all ones), which no pool row has: the DMA skips them
            skip = nl.ndarray((t, 1), dtype=i32, buffer=nl.sbuf)
            if lane == 0:
                nisa.tensor_scalar(dst=skip, data=odd, op0=nl.subtract, operand0=0, reverse0=True)  # 0 - odd
            else:
                nisa.tensor_scalar(dst=skip, data=odd, op0=nl.subtract, operand0=1)  # odd - 1
            at = nl.ndarray((t, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=at, data1=row, data2=skip, op=nl.bitwise_or)
            buf = nl.ndarray((t, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=buf,
                src=words.ap(pattern=[[D, t], [1, D]], offset=0, vector_offset=at, indirect_dim=0),
                oob_mode=oob_mode.skip,
            )
            nisa.tensor_copy(dst=buf.view(nl.uint8).slice(1, start=lane, end=2 * D, step=2), src=new)
            nisa.dma_copy(
                dst=words.ap(pattern=[[D, t], [1, D]], offset=0, vector_offset=at, indirect_dim=0),
                src=buf,
                oob_mode=oob_mode.skip,
            )
    return K


@nki.jit(mode="trace")
def kv_write_packed_k_kernel(K, k_new, slot):
    """Write the K rows of a decode step into the packed pool ``K`` in place.

    Args:
        K: the pool as it is bound, ``[pages, block / 2, D, 2]`` or ``[pages, 1, block / 2, D, 2]`` (one KV head), FP8 or
            its bytes as uint8. Mutated. Not squeezed by the caller: a view of the input made the compiler copy it.
        k_new: ``[n, D]`` uint8, the FP8 bytes of the new K rows.
        slot: ``[n, 1]`` int32, ``page * block + position`` of each row; ``-1`` skips the row.
    """
    return _kv_write_packed_k_body(K, k_new, slot, (0, 1))


@nki.jit(mode="trace")
def kv_write_packed_k_even_kernel(K, k_new, slot):
    """Single-lane (even positions only, lane 0) in-place packed-FP8 K write for prefill/verify two-pass calls."""
    return _kv_write_packed_k_body(K, k_new, slot, (0,))


@nki.jit(mode="trace")
def kv_write_packed_k_odd_kernel(K, k_new, slot):
    """Single-lane (odd positions only, lane 1) in-place packed-FP8 K write for prefill/verify two-pass calls."""
    return _kv_write_packed_k_body(K, k_new, slot, (1,))

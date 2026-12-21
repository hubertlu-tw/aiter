# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 BF16 attention for plain, one-token pages and six queries per KV head."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .unified_attention_2d import _tdm_gather, find_seq_idx


@gluon.jit
def attention_page1(
    Q,
    K,
    V,
    O,
    Maxima,
    Sums,
    Starts,
    Lengths,
    Table,
    sequences,
    pages,
    q_stride,
    table_stride,
    out_stride,
    scale,
    KV: gl.constexpr,
    SPLITS: gl.constexpr,
    DECODE: gl.constexpr,
    M: gl.constexpr,
    N: gl.constexpr,
):
    # Bound the descriptor to six heads so the two padding rows in LDS
    # never read from the next group.
    D: gl.constexpr = 128
    G: gl.constexpr = 6
    PAD: gl.constexpr = 8
    BQ: gl.constexpr = M // PAD
    block = gl.program_id(0)
    kv = gl.program_id(1)
    split = gl.program_id(2)
    if DECODE:
        seq = block
        start = block
        q_offset = 0
        q_len = 1
    else:
        seq = find_seq_idx(Starts, block, sequences, BQ)
        start = gl.load(Starts + seq)
        q_len = (gl.load(Starts + seq + 1) - start).to(gl.int32)
        q_offset = ((block - start // BQ - seq) * BQ).to(gl.int32)
        if q_offset >= q_len:
            return

    # SGLang uses int64 lengths. LDS slot indices must be int32; global
    # token and page-table base offsets stay 64-bit.
    length = gl.load(Lengths + seq).to(gl.int32)
    tiles = (length + N * SPLITS - 1) // (N * SPLITS)
    first = split * tiles
    end = gl.minimum(length, length - q_len + q_offset + BQ)
    last = gl.minimum(first + tiles, (end + N - 1) // N)
    if (first >= last) & (SPLITS > 1):
        return

    MMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    A: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=8)
    B: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=8)
    ROWS: gl.constexpr = gl.SliceLayout(1, MMA)
    COLS: gl.constexpr = gl.SliceLayout(0, MMA)
    SH: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    SHQ: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    q_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        Q + start.to(gl.int64) * q_stride + kv * G * D,
        [q_len, G, D],
        [q_stride, D, 1],
        [BQ, PAD, D],
        SHQ,
    )
    qs = gl.allocate_shared_memory(gl.bfloat16, [BQ, PAD, D], SHQ)
    gl.amd.gfx1250.tdm.async_load(q_desc, [q_offset, 0, 0], qs)
    ks = gl.allocate_shared_memory(gl.bfloat16, [2, N, D], SH)
    vs = gl.allocate_shared_memory(gl.bfloat16, [2, N, D], SH)
    row = gl.arange(0, M, layout=ROWS)
    pos = q_offset + row // PAD
    head = kv * G + row % PAD
    live = (row % PAD < G) & (pos < q_len)
    horizon = length - q_len + pos + 1
    table = Table + seq.to(gl.int64) * table_stride
    acc = gl.zeros([M, D], gl.float32, layout=MMA)
    maximum = gl.full([M], float("-inf"), gl.float32, layout=ROWS)
    total = gl.zeros([M], gl.float32, layout=ROWS)
    # Duplicate a live page for the masked tail. Unused entries in the
    # page table or KV pool can contain arbitrary indices or NaNs.
    limit = gl.maximum(length - 1, 0)
    kd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        K + kv * D, [pages, D], [KV * D, 1], [N, D], SH
    )
    vd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        V + kv * D, [pages, D], [KV * D, 1], [N, D], SH
    )
    cols = gl.arange(0, N, layout=gl.BlockedLayout([N], [32], [1], [0]))
    ids = gl.load(
        table + gl.minimum(first * N + cols, limit), mask=length > 0, other=0
    ).to(gl.int32)
    _tdm_gather(kd, ids, ks.index(0))
    _tdm_gather(vd, ids, vs.index(0))
    gl.amd.gfx1250.tdm.async_wait(2)
    q = qs.reshape([M, D]).load(layout=A)
    for tile in range(first, last):
        # One wave owns both slots. Only the next K/V pair may remain in flight.
        slot = (tile - first) & 1
        if tile + 1 < last:
            ids = gl.load(table + gl.minimum((tile + 1) * N + cols, limit)).to(gl.int32)
            _tdm_gather(kd, ids, ks.index(1 - slot))
            _tdm_gather(vd, ids, vs.index(1 - slot))
            gl.amd.gfx1250.tdm.async_wait(2)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        k = ks.index(slot).permute([1, 0]).load(layout=B)
        v = vs.index(slot).load(layout=B)
        scores = gl.amd.gfx1250.wmma(q, k, gl.zeros([M, N], gl.float32, layout=MMA))
        col = tile * N + gl.arange(0, N, layout=COLS)
        scores = gl.where(
            col[None, :] < horizon[:, None], scores * scale, float("-inf")
        )
        new_max = gl.maximum(maximum, gl.max(scores, 1))
        alpha = gl.exp2(maximum - new_max)
        prob = gl.exp2(scores - new_max[:, None])
        total = total * alpha + gl.sum(prob, 1)
        maximum = new_max
        p = gl.convert_layout(prob.to(gl.bfloat16), layout=A)
        acc = gl.amd.gfx1250.wmma(p, v, acc * alpha[:, None])

    gl.amd.gfx1250.tdm.async_wait(0)
    d = gl.arange(0, D, layout=COLS)
    token = start.to(gl.int64) + pos
    if SPLITS > 1:
        partial = (token * (KV * G) + head) * SPLITS + split
        gl.store(Maxima + partial, maximum, mask=live)
        gl.store(Sums + partial, total, mask=live)
        base = partial * D
    else:
        acc = acc / gl.where(total > 0, total, 1.0)[:, None]
        base = token * out_stride + head * D
    gl.store(
        O + base[:, None] + d[None, :], acc.to(O.dtype.element_ty), mask=live[:, None]
    )


# Two BF16 caches with two D128 heads: 1 KiB per row, 128 MiB per call.
_PACK_ROW_LIMIT = 128 * 1024


def use_gqa6_pack(tokens, sequences, rows, kv_heads):
    # Amortize the copy over enough queries, even with a padded page table.
    return kv_heads == 2 and tokens >= 64 * sequences and tokens <= rows <= 128 * tokens


@gluon.jit
def _pack_page1(
    K,
    V,
    Ids,
    Lengths,
    KO,
    VO,
    stride_or_start,
    pitch,
    batch,
    FLAT: gl.constexpr,
    SLOTS: gl.constexpr,
):
    # Read live lengths on replay. Padded table entries need not be valid IDs.
    L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    rows = gl.program_id(0) * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, 256, layout=gl.SliceLayout(0, L))
    seq = gl.program_id(1)
    if FLAT and SLOTS:
        base = gl.load(Lengths + seq)
        length = gl.load(Lengths + seq + 1) - base
    elif FLAT:
        base = 0
        length = gl.load(Lengths + batch) - stride_or_start
    else:
        base = seq.to(gl.int64) * stride_or_start
        length = gl.load(Lengths + seq)
    valid = (rows < length) & (rows < pitch)
    page = gl.load(Ids + base + rows, mask=valid, other=0)
    src = page.to(gl.int64)[:, None] * 256 + col[None, :]
    dst = (seq * pitch + rows[:, None]) * 256 + col[None, :]
    k = gl.load(K + src)
    v = gl.load(V + src)
    gl.store(KO + dst, k, mask=valid[:, None])
    gl.store(VO + dst, v, mask=valid[:, None])


def pack_gqa6_kv(k, v, ids, lengths):
    """Gather either flat ragged IDs + offsets or a page table + live lengths."""
    flat = ids.ndim == 1
    batch = lengths.numel() - int(flat)
    assert ids.stride(-1) == 1 and lengths.is_contiguous()
    assert k.is_contiguous() and v.is_contiguous() and k.shape == v.shape
    assert k.shape[-2:] == (2, 128) and k.dtype == v.dtype == torch.bfloat16
    assert ids.numel() <= _PACK_ROW_LIMIT
    assert flat or (ids.ndim == 2 and ids.size(0) == batch)
    ko = k.new_empty((ids.numel(), 2, 128))
    vo = torch.empty_like(ko)
    pitch = ids.size(-1)
    _pack_page1[((pitch + 3) // 4, 1 if flat else batch)](
        k,
        v,
        ids,
        lengths,
        ko,
        vo,
        0 if flat else ids.stride(0),
        pitch,
        batch,
        flat,
        False,
        num_warps=4,
    )
    return ko, vo


def paged_prefill_gqa6(q, k, v, out, cu_q, lengths, ids, scale, max_kv):
    """Reuse the same pair of KV buffers across sequence groups on this stream."""
    flat = ids.ndim == 1
    if ids.numel() <= _PACK_ROW_LIMIT:
        ko, vo = pack_gqa6_kv(k, v, ids, lengths)
        return prefill_gqa6_gfx1250(
            q, ko, vo, out, cu_q, lengths, scale, pitch=None if flat else ids.size(1)
        )

    # Use a static upper bound: the longest live request can change on replay.
    pitch = max_kv if flat else ids.size(1)
    if not pitch or pitch > _PACK_ROW_LIMIT:
        return None
    sequences = cu_q.numel() - 1
    capacity = _PACK_ROW_LIMIT // pitch
    groups = (sequences + capacity - 1) // capacity

    # A window owns sequences that start in its first `step` rows.
    # The extra `pitch` rows hold the tail of the last such sequence.
    if flat and pitch < _PACK_ROW_LIMIT:
        width = _PACK_ROW_LIMIT - pitch
        windows = (ids.numel() + width - 1) // width
        if windows < groups:
            step = (ids.numel() + windows - 1) // windows
            ko = k.new_empty((step + pitch, 2, 128))
            vo = torch.empty_like(ko)
            for start in range(0, ids.numel(), step):
                count = min(step + pitch, ids.numel() - start)
                _pack_page1[((count + 3) // 4, 1)](
                    k,
                    v,
                    ids[start:],
                    lengths,
                    ko,
                    vo,
                    start,
                    count,
                    sequences,
                    True,
                    False,
                    num_warps=4,
                )
                prefill_gqa6_gfx1250(
                    q, ko, vo, out, cu_q, lengths, scale, slots=(start, step, 0)
                )
            return out

    # Balance the groups so the last pass does not run nearly empty.
    group = (sequences + groups - 1) // groups
    ko = k.new_empty((group * pitch, 2, 128))
    vo = torch.empty_like(ko)
    for start in range(0, sequences, group):
        size = min(group, sequences - start)
        _pack_page1[((pitch + 3) // 4, size)](
            k,
            v,
            ids if flat else ids[start:],
            lengths[start:],
            ko,
            vo,
            ids.stride(0),
            pitch,
            size,
            flat,
            True,
            num_warps=4,
        )
        prefill_gqa6_gfx1250(
            q,
            ko,
            vo,
            out,
            cu_q,
            lengths,
            scale,
            pitch=None if flat else pitch,
            slots=(start, size, pitch),
        )
    return out


@gluon.jit
def prefill_page1(
    Q,
    K,
    V,
    O,
    QStarts,
    KStarts,
    pitch,
    slot_start,
    slot_count,
    slot_pitch,
    sequences,
    qs,
    ks,
    vs,
    os,
    scale,
    M: gl.constexpr,
    N: gl.constexpr,
):
    # One head per workgroup: every WMMA row is a query, even for GQA6.
    D: gl.constexpr = 128
    block = gl.program_id(1)
    head = gl.program_id(0)
    seq = find_seq_idx(QStarts, block, sequences, M)
    start = gl.load(QStarts + seq)
    length = gl.load(QStarts + seq + 1) - start
    i = block - start // M - seq
    if i * M >= length:
        return
    # Launch the longest causal tiles first.
    offset = ((length - 1) // M - i) * M
    if gl.constexpr(pitch is None):
        first = gl.load(KStarts + seq)
        n = gl.load(KStarts + seq + 1) - first
    else:
        first = seq * pitch
        n = gl.load(KStarts + seq).to(gl.int32)
    if gl.constexpr(slot_pitch is not None):
        # A zero pitch selects row windows instead of per-sequence slots.
        index = gl.where(slot_pitch == 0, first, seq) - slot_start
        if (index < 0) | (index >= slot_count):
            return
        first = index * gl.maximum(slot_pitch, 1)
    end = gl.minimum(n, n - length + offset + M)
    tiles = (end + N - 1) // N
    MMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    A: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=8)
    B: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=8)
    ROWS: gl.constexpr = gl.SliceLayout(1, MMA)
    COLS: gl.constexpr = gl.SliceLayout(0, MMA)
    SH: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    # K is read transposed, V in row order. Skew their LDS rows separately.
    SK: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, 8]], [N, D], [1, 0])
    SV: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 16]], [N, D], [1, 0]
    )
    qd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        Q + start.to(gl.int64) * qs + head * D, [length, D], [qs, 1], [M, D], SH
    )
    qbuf = gl.allocate_shared_memory(gl.bfloat16, [M, D], SH)
    gl.amd.gfx1250.tdm.async_load(qd, [offset, 0], qbuf)
    kv = head // 6
    kd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        K + first.to(gl.int64) * ks + kv * D, [n, D], [ks, 1], [N, D], SK
    )
    vd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        V + first.to(gl.int64) * vs + kv * D, [n, D], [vs, 1], [N, D], SV
    )
    kbuf = gl.allocate_shared_memory(gl.bfloat16, [2, N, D], SK)
    vbuf = gl.allocate_shared_memory(gl.bfloat16, [2, N, D], SV)
    gl.amd.gfx1250.tdm.async_load(kd, [0, 0], kbuf.index(0))
    gl.amd.gfx1250.tdm.async_load(vd, [0, 0], vbuf.index(0))
    pos = offset + gl.arange(0, M, layout=ROWS)
    horizon = n - length + pos + 1
    acc = gl.zeros([M, D], gl.float32, layout=MMA)
    maximum = gl.full([M], float("-inf"), gl.float32, layout=ROWS)
    total = gl.zeros([M], gl.float32, layout=ROWS)
    gl.amd.gfx1250.tdm.async_wait(2)
    q = qbuf.load(layout=A)
    for tile in range(tiles):
        slot = tile & 1
        if tile + 1 < tiles:
            gl.amd.gfx1250.tdm.async_load(kd, [(tile + 1) * N, 0], kbuf.index(1 - slot))
            gl.amd.gfx1250.tdm.async_load(vd, [(tile + 1) * N, 0], vbuf.index(1 - slot))
            gl.amd.gfx1250.tdm.async_wait(2)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        k = kbuf.index(slot).permute([1, 0]).load(layout=B)
        scores = gl.amd.gfx1250.wmma(q, k, gl.zeros([M, N], gl.float32, layout=MMA))
        col = tile * N + gl.arange(0, N, layout=COLS)
        scores = gl.where(
            col[None, :] < horizon[:, None], scores * scale, float("-inf")
        )
        new_max = gl.maximum(maximum, gl.max(scores, 1))
        alpha = gl.exp2(maximum - new_max)
        prob = gl.exp2(scores - new_max[:, None])
        total = total * alpha + gl.sum(prob, 1)
        maximum = new_max
        p = gl.convert_layout(prob.to(gl.bfloat16), layout=A)
        v = vbuf.index(slot).load(layout=B)
        acc = gl.amd.gfx1250.wmma(p, v, acc * alpha[:, None])
    gl.amd.gfx1250.tdm.async_wait(0)
    d = gl.arange(0, D, layout=COLS)
    base = (start.to(gl.int64) + pos) * os + head * D
    result = acc / total[:, None]
    gl.store(
        O + base[:, None] + d[None, :],
        result.to(gl.bfloat16),
        mask=pos[:, None] < length,
    )


def prefill_gqa6_gfx1250(q, k, v, out, cu_q, cu_k, scale, *, pitch=None, slots=None):
    """Causal BF16 THD prefill, D128, with packed int32 query and KV offsets.

    Token strides may differ (e.g. views of a fused QKV projection). Each KV
    sequence includes its prefix and ends with the corresponding query chunk.
    With fixed-pitch slots, cu_k contains live lengths instead of offsets.
    """
    tokens, heads, dim = q.shape
    assert dim == 128 and heads == 6 * k.size(1)
    assert v.shape == k.shape and k.size(2) == dim and out.shape == q.shape
    assert cu_q.ndim == cu_k.ndim == 1 and cu_q.dtype == torch.int32
    assert cu_q.is_contiguous() and cu_k.is_contiguous()
    if pitch is None:
        assert cu_q.shape == cu_k.shape and cu_k.dtype == torch.int32
    else:
        assert cu_q.numel() == cu_k.numel() + 1
        assert slots is not None or k.size(0) == cu_k.numel() * pitch
    for t in (q, k, v, out):
        assert t.dtype == torch.bfloat16 and t.stride()[1:] == (dim, 1)
    sequences = cu_q.numel() - 1
    m, n = (16, 32) if tokens < 1024 else (32, 64)
    if cu_q is not cu_k and tokens < 1024 and k.size(0) >= 2048:
        n = 64
    prefill_page1[(heads, tokens // m + sequences)](
        q,
        k,
        v,
        out,
        cu_q,
        cu_k,
        pitch,
        *(slots or (None, None, None)),
        sequences,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        out.stride(0),
        scale * 1.4426950408889634,
        m,
        n,
        num_warps=1,
        num_stages=1,
    )
    return out

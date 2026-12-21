# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression coverage for gfx1250 unified BF16 attention with one-token pages."""

import importlib

import pytest
import torch

ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
pytestmark = pytest.mark.skipif(
    ua.DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"), reason="gfx1250 TDM and WMMA"
)


@pytest.mark.parametrize(
    "batch,queries,n",
    [(1, 1, 4097), (64, 1, 257), (496, 1, 129), (512, 1, 129), (3, 17, 131)],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_native_gqa6_page1(monkeypatch, batch, queries, n, dtype):
    def unexpected_route(*args, **kwargs):
        pytest.fail("expected native gfx1250 attention and reduction")

    for name in (
        "_unified_attention_2d_triton",
        "_unified_attention_3d_triton",
        "_reduce_segments_triton",
    ):
        monkeypatch.setattr(ua, name, unexpected_route)
    torch.manual_seed(31051)
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch * queries, 16, 128, **kw)[:, :12]
    k = torch.randn(batch * n, 1, 2, 128, **kw)
    v = torch.randn_like(k)
    storage = torch.full((batch * queries, 14, 128), -123, **kw)
    out = storage[:, 1:13]
    index = torch.randperm(batch * n, device="cuda").view(batch, n)
    table = index.int()
    starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * queries
    lengths = torch.full((batch,), n, device="cuda", dtype=dtype)
    scale = 128**-0.5

    def run():
        ua.unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=starts,
            max_seqlen_q=queries,
            seqused_k=lengths,
            max_seqlen_k=n,
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            block_table=table,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            backend="gluon",
        )

    def check():
        def gather(t):
            return t[index, 0].transpose(1, 2).float()

        query = q.view(batch, queries, 2, 6, 128).permute(0, 2, 3, 1, 4).float()
        scores = query @ gather(k)[:, :, None].transpose(-1, -2) * scale
        limit = lengths[:, None] - queries + torch.arange(queries, device="cuda") + 1
        mask = torch.arange(n, device="cuda") >= limit[:, :, None]
        prob = scores.masked_fill(mask[:, None, None], -torch.inf).softmax(-1)
        ref = (prob @ gather(v)[:, :, None]).permute(0, 3, 1, 2, 4).reshape_as(q)
        torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.01)
        assert (storage[:, [0, 13]] == -123).all()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for size in (queries, max(queries, 33), n):
            lengths.fill_(size)
            table.copy_(index)
            table[:, size:] = -1
            out.fill_(torch.nan)
            v.normal_()
            graph.replay()
            check()


@pytest.mark.parametrize("tokens", [255, 1025])
@pytest.mark.parametrize("prefix", [False, True])
def test_packed_gqa6_prefill(tokens, prefix):
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_page1 import (
        prefill_gqa6_gfx1250,
    )

    torch.manual_seed(31051)
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    extra = 63 if prefix else 0
    fused = torch.randn(tokens, 16, 128, **kw)
    q = fused[:, :12]
    cache = torch.randn(tokens + extra, 4, 128, **kw)
    ids = torch.randperm(tokens + extra, device="cuda", dtype=torch.int32)
    cu_q = torch.zeros(4, device="cuda", dtype=torch.int32)
    cu_k = torch.zeros_like(cu_q)
    buf = torch.full((tokens, 14, 128), -123, **kw)
    out = buf[:, 1:13]

    def kv():
        if not prefix:
            return fused[:, 12:14], fused[:, 14:]
        return cache[:, :2].index_select(0, ids), cache[:, 2:].index_select(0, ids)

    def run():
        prefill_gqa6_gfx1250(q, *kv(), out, cu_q, cu_k, 128**-0.5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for step, (a, b) in enumerate(((1, 65), (33, 128), (63, 129))):
            qs = [0, a, b, tokens]
            ks = [0, a + extra, b + extra, tokens + extra]
            cu_q.copy_(torch.tensor(qs, dtype=torch.int32))
            cu_k.copy_(torch.tensor(ks, dtype=torch.int32))
            if step == 0:
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run()
            out.fill_(torch.nan)
            fused.normal_()
            ids.copy_(ids.roll(13))
            graph.replay()
            k, v = kv()
            for i in range(3):
                query = q[qs[i] : qs[i + 1]].transpose(0, 1).float()
                key = (
                    k[ks[i] : ks[i + 1]].transpose(0, 1).float().repeat_interleave(6, 0)
                )
                val = (
                    v[ks[i] : ks[i + 1]].transpose(0, 1).float().repeat_interleave(6, 0)
                )
                scores = query @ key.transpose(1, 2) * 128**-0.5
                offset = key.size(1) - query.size(1)
                mask = torch.ones_like(scores, dtype=torch.bool).triu(1 + offset)
                ref = scores.masked_fill(mask, -torch.inf).softmax(-1) @ val
                torch.testing.assert_close(
                    out[qs[i] : qs[i + 1]].float(),
                    ref.transpose(0, 1),
                    atol=0.015,
                    rtol=0.01,
                )
            assert (buf[:, [0, 13]] == -123).all()


def test_gqa6_pack_limits():
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_page1 import (
        use_gqa6_pack,
    )

    assert use_gqa6_pack(8192, 8, 65536, 2)
    assert use_gqa6_pack(897, 1, 16385, 2)
    assert use_gqa6_pack(8192, 8, 131072, 2)
    assert use_gqa6_pack(8192, 8, 131073, 2)
    assert not use_gqa6_pack(511, 8, 4096, 2)
    assert use_gqa6_pack(256, 1, 16385, 2)
    assert not use_gqa6_pack(256, 1, 32769, 2)
    assert not use_gqa6_pack(8192, 8, 65536, 4)


@pytest.mark.parametrize(
    "flat,limit",
    [(False, 131072), (True, 131072), (False, 4102), (True, 4102), (True, 6050)],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_gqa6_prefix_replay(monkeypatch, flat, limit, dtype):
    from aiter.ops.triton._gluon_kernels.gfx1250.attention import (
        unified_attention_page1 as kernels,
    )

    # The smaller limits force slot reuse. The 6050-row case also
    # reserves a larger context than the longest live sequence.
    monkeypatch.setattr(kernels, "_PACK_ROW_LIMIT", limit)

    torch.manual_seed(31051)
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    tokens, pitch = 513, 2051
    q = torch.randn(tokens, 16, 128, **kw)[:, :12]
    cache = torch.randn(2, 3 * pitch, 1, 2, 128, **kw)
    k, v = cache.unbind()
    buf = torch.full((tokens, 14, 128), -123, **kw)
    out = buf[:, 1:13]
    cu = torch.empty(4, device="cuda", dtype=torch.int32)
    lens = torch.empty(3, device="cuda", dtype=dtype)
    offsets = torch.empty_like(cu)
    table = torch.empty((3, pitch + 7), device="cuda", dtype=torch.int32)[:, :pitch]
    ids = torch.empty(3 * pitch, device="cuda", dtype=torch.int32)

    def run():
        if flat:
            kernels.paged_prefill_gqa6(
                q,
                k,
                v,
                out,
                cu,
                offsets,
                ids,
                128**-0.5,
                2900 if limit == 6050 else pitch,
            )
        else:
            ua.unified_attention(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu,
                max_seqlen_q=tokens,
                seqused_k=lens,
                max_seqlen_k=pitch,
                softmax_scale=128**-0.5,
                causal=True,
                window_size=(-1, -1),
                block_table=table,
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                backend="gluon",
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for step, (qs, ns) in enumerate(
            [
                ([0, 129, 258, 513], [pitch, 1563, 1025]),
                ([0, 32, 32, 513], [33, 0, 481]),
                ([0, 0, 512, 513], [0, pitch, 17]),
                ([0, 255, 512, 513], [2049, 257, pitch]),
            ]
        ):
            cu.copy_(torch.tensor(qs))
            lens.copy_(torch.tensor(ns))
            order = torch.randperm(3 * pitch, device="cuda").view(3, pitch)
            table.fill_(-1)
            ids.fill_(-1)
            starts = [0]
            for i, n in enumerate(ns):
                table[i, :n].copy_(order[i, :n])
                ids[starts[-1] : starts[-1] + n].copy_(order[i, :n])
                starts.append(starts[-1] + n)
            offsets.copy_(torch.tensor(starts))
            if step == 0:
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run()
            q.normal_()
            cache.normal_()
            out.fill_(torch.nan)
            graph.replay()
            for i, n in enumerate(ns):
                a, b = qs[i : i + 2]
                if a == b:
                    continue
                query = q[a:b].transpose(0, 1).float()
                key, val = (
                    x[order[i, :n], 0].transpose(0, 1).float().repeat_interleave(6, 0)
                    for x in (k, v)
                )
                scores = query @ key.transpose(1, 2) * 128**-0.5
                mask = torch.ones_like(scores, dtype=torch.bool).triu(n - (b - a) + 1)
                ref = scores.masked_fill(mask, -torch.inf).softmax(-1) @ val
                torch.testing.assert_close(
                    out[a:b].float(), ref.transpose(0, 1), atol=0.015, rtol=0.01
                )
            assert (buf[:, [0, 13]] == -123).all()

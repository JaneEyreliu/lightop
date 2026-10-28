# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy + performance tests for the fast SiLU path of fuse_silu_mul_clamp_quant.

The fast path (d in {512, 1024, 1536, 2048, 3072, 4096}, BF16/FP16, no GELU,
no smooth) keeps clamp -> SiLU -> mul in FP32 registers, the same way as
act_and_mul_fp8_quant_kernel_opt1_one_with_limit_chunked_exact_e4m3.  It is
therefore compared against an FP32 reference.  The legacy kernel rounds every
intermediate to BF16 and is still reachable with
LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY=1; it is compared against the BF16-ordered
reference.

Run directly for the benchmark table:
    python test_fuse_silu_mul_clamp_quant_fast.py
"""

import os
from contextlib import contextmanager

import pytest
import torch

from lightop import fuse_silu_mul_clamp_quant, fuse_silu_mul_clamp_quant_ep

LIMIT = 10.0
FAST_HIDDEN = [512, 1024, 1536, 2048, 3072, 4096]
FALLBACK_HIDDEN = [128, 768, 2560, 8192]
LEGACY_ENV = "LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA/ROCm 设备"
)


@contextmanager
def legacy_kernel(enabled: bool):
    old = os.environ.get(LEGACY_ENV)
    os.environ[LEGACY_ENV] = "1" if enabled else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(LEGACY_ENV, None)
        else:
            os.environ[LEGACY_ENV] = old


def _reference_fp32(input: torch.Tensor, limit: float):
    """clamp -> SiLU -> mul in FP32, per-token symmetric INT8 quant."""
    hidden = input.shape[-1] // 2
    gate = input[..., :hidden].float().clamp(max=limit)
    up = input[..., hidden:].float().clamp(min=-limit, max=limit)
    activated = gate * torch.sigmoid(gate) * up
    absmax = activated.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10)
    scales = absmax / 127.0
    quantized = torch.round(activated / scales).clamp(-128, 127).to(torch.int8)
    return quantized, scales, activated


def _reference_bf16(input: torch.Tensor, limit: float):
    """Legacy ordering: every intermediate rounded to the input dtype."""
    hidden = input.shape[-1] // 2
    gate = input[..., :hidden].clamp(max=limit)
    up = input[..., hidden:].clamp(min=-limit, max=limit)
    activated = torch.nn.functional.silu(gate) * up
    absmax = activated.float().abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10)
    scales = absmax / 127.0
    quantized = torch.round(activated.float() / scales).clamp(-128, 127)
    return quantized.to(torch.int8), scales


def _make_input(shape, dtype=torch.bfloat16, seed=0, scale=4.0):
    torch.manual_seed(seed)
    x = torch.randn(shape, device="cuda", dtype=torch.float32) * scale
    hidden = shape[-1] // 2
    # Hit both clamp boundaries in the first row of gate and up.
    edge = torch.tensor([-12.0, -10.0, -9.5, 0.0, 9.5, 10.0, 10.5, 12.0])
    x.view(-1, shape[-1])[0, :8] = edge
    x.view(-1, shape[-1])[0, hidden : hidden + 8] = edge
    return x.to(dtype)


def _assert_int8_close(actual_q, actual_s, expected_q, expected_s, max_q_diff, scale_rtol):
    diff = (actual_q.to(torch.int16) - expected_q.to(torch.int16)).abs()
    assert diff.max().item() <= max_q_diff, f"max int8 diff {diff.max().item()}"
    # Off-by-one only at .5 rounding ties: must be rare.
    assert diff.ne(0).float().mean().item() < 1.0e-3
    torch.testing.assert_close(actual_s, expected_s, rtol=scale_rtol, atol=1.0e-12)


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 7, 4099])
@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fast_path_matches_fp32_reference(tokens, hidden, dtype):
    x = _make_input((tokens, 2 * hidden), dtype=dtype, seed=hidden + tokens)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    rq, rs, _ = _reference_fp32(x, LIMIT)
    _assert_int8_close(q, s, rq, rs, max_q_diff=1, scale_rtol=1.0e-5)


@pytest.mark.parametrize("hidden", FAST_HIDDEN)
def test_fast_path_not_worse_than_legacy(hidden):
    """Dequantized error vs the FP32 ground truth must not regress."""
    x = _make_input((2048, 2 * hidden), seed=7 * hidden)
    _, _, truth = _reference_fp32(x, LIMIT)
    q_new, s_new = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    err_new = (q_new.float() * s_new - truth).abs().mean().item()
    err_old = (q_old.float() * s_old - truth).abs().mean().item()
    assert err_new <= err_old * 1.001, (err_new, err_old)
    # The two paths only differ by BF16 rounding of intermediates.
    diff = (q_new.to(torch.int16) - q_old.to(torch.int16)).abs()
    assert diff.max().item() <= 2
    torch.testing.assert_close(s_new, s_old, rtol=1.0e-2, atol=1.0e-12)


@pytest.mark.parametrize("hidden", FAST_HIDDEN)
def test_legacy_env_keeps_bf16_ordering(hidden):
    x = _make_input((33, 2 * hidden), seed=hidden)
    with legacy_kernel(True):
        q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    rq, rs = _reference_bf16(x, LIMIT)
    diff = (q.to(torch.int16) - rq.to(torch.int16)).abs()
    assert diff.max().item() <= 1
    torch.testing.assert_close(s, rs, rtol=1.0e-6, atol=1.0e-8)


@pytest.mark.parametrize("hidden", FALLBACK_HIDDEN)
def test_uncovered_hidden_falls_back_to_legacy(hidden):
    x = _make_input((9, 2 * hidden), seed=hidden)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


def test_misaligned_input_falls_back_to_legacy():
    hidden, tokens = 2048, 5
    buf = torch.empty(tokens * 2 * hidden + 1, device="cuda", dtype=torch.bfloat16)
    x = buf[1:].view(tokens, 2 * hidden)
    x.copy_(_make_input((tokens, 2 * hidden), seed=3))
    assert x.is_contiguous() and x.data_ptr() % 32 != 0
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


@pytest.mark.parametrize("hidden", [1024, 2048, 4096])
def test_fast_path_zero_row_scale(hidden):
    x = torch.zeros((3, 2 * hidden), device="cuda", dtype=torch.bfloat16)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.count_nonzero(q).item() == 0
    torch.testing.assert_close(
        s, torch.full_like(s, 1.0e-10 / 127.0), rtol=1.0e-6, atol=0
    )


@pytest.mark.parametrize("hidden", [1536, 2048])
def test_fast_path_saturated_rows(hidden):
    """Rows clamped everywhere must quantize exactly to +-127."""
    x = torch.full((4, 2 * hidden), 50.0, device="cuda", dtype=torch.bfloat16)
    x[1, hidden:] = -50.0
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.all(q[0] == 127) and torch.all(q[1] == -127)
    rq, rs, _ = _reference_fp32(x, LIMIT)
    assert torch.equal(q, rq)
    torch.testing.assert_close(s, rs, rtol=1.0e-5, atol=0)


@pytest.mark.parametrize("hidden", [1024, 2048, 3072])
@pytest.mark.parametrize("valid", [0, 1, 777, 2000])
@pytest.mark.parametrize("expect_m", [-1, 64])
def test_fast_path_num_local_tokens(hidden, valid, expect_m):
    tokens = 2000
    x = _make_input((tokens, 2 * hidden), seed=valid + hidden)
    nlt = torch.tensor([valid], device="cuda", dtype=torch.int32)
    q = torch.full((tokens, hidden), 99, device="cuda", dtype=torch.int8)
    s = torch.full((tokens, 1), -1.0, device="cuda", dtype=torch.float32)
    fuse_silu_mul_clamp_quant(
        x, LIMIT, output=q, scales=s, num_local_tokens_tensor=nlt, expect_m=expect_m
    )
    rq, rs, _ = _reference_fp32(x[:valid], LIMIT)
    if valid:
        _assert_int8_close(q[:valid], s[:valid], rq, rs, max_q_diff=1, scale_rtol=1.0e-5)
    # Rows past the device-side count must stay untouched.
    assert torch.all(q[valid:] == 99)
    assert torch.all(s[valid:] == -1.0)


@pytest.mark.parametrize("hidden", [1024, 1536, 2048])
@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
def test_fast_path_ep_masked(hidden, expect_m):
    experts, tokens = 5, 9
    mask_m = torch.tensor([tokens, 5, 1, 0, -3], device="cuda", dtype=torch.int32)
    x = _make_input((experts, tokens, 2 * hidden), seed=hidden + expect_m)
    q, s = fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask_m, expect_m)
    q2, s2 = fuse_silu_mul_clamp_quant(x, LIMIT, mask_m=mask_m, expect_m=expect_m)
    rq, rs, _ = _reference_fp32(x, LIMIT)
    valid = torch.arange(tokens, device="cuda").unsqueeze(0) < mask_m.unsqueeze(1)
    _assert_int8_close(q[valid], s[valid], rq[valid], rs[valid], max_q_diff=1, scale_rtol=1.0e-5)
    assert torch.equal(q2[valid], q[valid])
    assert torch.equal(s2[valid], s[valid])


@pytest.mark.parametrize("use_gelu", [False, True])
def test_gelu_and_smooth_keep_legacy_kernel(use_gelu):
    hidden = 2048
    x = _make_input((17, 2 * hidden), seed=11)
    smooth = torch.empty(hidden, device="cuda", dtype=torch.float32).uniform_(0.5, 1.5)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(
            x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth
        )
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


# --------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------


def _bench_us(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def _bench_pair(tokens, hidden, dtype=torch.bfloat16):
    x = _make_input((tokens, 2 * hidden), dtype=dtype, seed=0, scale=3.0)
    q = torch.empty((tokens, hidden), device="cuda", dtype=torch.int8)
    s = torch.empty((tokens, 1), device="cuda", dtype=torch.float32)
    run = lambda: fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=s)
    t_new = _bench_us(run)
    with legacy_kernel(True):
        t_old = _bench_us(run)
    nbytes = x.numel() * x.element_size() + q.numel() + s.numel() * 4
    return t_new, t_old, nbytes


# HY4 prefill expert activation: ~25k routed tokens per rank, moe d=2048.
@pytest.mark.parametrize("tokens,hidden", [(25088, 2048), (8192, 2048), (8192, 3072)])
def test_fast_path_speedup(tokens, hidden):
    t_new, t_old, nbytes = _bench_pair(tokens, hidden)
    print(
        f"\n[swiglu_clamp_quant] tokens={tokens} d={hidden} "
        f"fast={t_new:.1f}us ({nbytes / t_new / 1e3:.0f} GB/s) "
        f"legacy={t_old:.1f}us ({nbytes / t_old / 1e3:.0f} GB/s) "
        f"speedup={t_old / t_new:.2f}x"
    )
    # Measured ~2.9x on gfx938; keep slack for noisy shared CI GPUs.
    assert t_new < t_old / 1.8


def main():
    print(f"{'tokens':>7} {'d':>5} {'fast(us)':>9} {'GB/s':>6} {'legacy(us)':>10} {'GB/s':>6} {'speedup':>7}")
    for hidden in FAST_HIDDEN:
        for tokens in [128, 1024, 8192, 25088]:
            t_new, t_old, nbytes = _bench_pair(tokens, hidden)
            print(
                f"{tokens:7d} {hidden:5d} {t_new:9.1f} {nbytes / t_new / 1e3:6.0f} "
                f"{t_old:10.1f} {nbytes / t_old / 1e3:6.0f} {t_old / t_new:6.2f}x"
            )


if __name__ == "__main__":
    main()

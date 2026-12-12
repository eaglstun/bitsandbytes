# Phases M2–M3: native `gemv_4bit` and `gemm_4bit`

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

**Status: complete and green.** Both 4-bit matmuls run natively per the [03-matmul-spike](03-matmul-spike.md) decision. Phase-M4 full
suite: **328 passed** under `BNB_MPS_REQUIRE_NATIVE=1` (plus the known, unrelated lion strict-xfail
XPASS, [08-fixes](08-fixes.md)). Wall-clock numbers below are steady-state (warmed, back-to-back calls) on this machine;
DVFS makes idle-gapped calls slower.

## Phase M2 — `gemv_4bit` (M == 1): hand-fused Metal kernel (Option B)

`gemv_4bit_fp32/fp16/bf16` in `csrc/mps_kernels.metal`: one SIMD-group per output element, uint4
loads of packed B, in-register nf4/fp4 dequant (weights rounded to the activation dtype, matching
the oracle's `B_dq.to(dtype)`), fp32 fma accumulation with split accumulators, `simd_sum`
reduction. **B_dq is never materialized.** Router guards: true M==1, K % 32 == 0, power-of-two
blocksize ≥ 32, 16-entry code, packed-size check; anything else falls back to dequant+`F.linear`.

- Parity: all gemv tests green under `BNB_MPS_REQUIRE_NATIVE=1`, native asserted via spy; K%32≠0
  and native-absent fallbacks asserted.
- Wall-clock vs the dequant+`F.linear` baseline (nf4/bs64, 50 iters): **3.4–6.2x** across
  fp16/bf16/fp32 on the [03-matmul-spike](03-matmul-spike.md) shapes (e.g. fp16 4096×4096: 0.31ms vs 1.64ms; 11008×4096: 0.51ms vs
  1.76ms). Kernel-only GPU time ~0.11–0.14ms for the ~25 MB shapes when clocked up ≈ **~230 GB/s**
  effective read (vs the standalone dequant kernel's ~54 GB/s). Bench:
  `benchmarks_wip/bench_gemv_fused.py`.

## Phase M3 — `gemm_4bit` (general M): chunked dequant + `MPSMatrixMultiplication` (Option A)

`bnb_mps_gemm_4bit` in `csrc/mps_ops.mm` encodes, on **one command buffer / one commit / one
blocking wait**: (1) a chunked dequant kernel (`dequantize_4bit_chunked_fp32/fp16`, one thread per
32-element uint4 chunk) writing `(T)(code[nib]*absmax)` into a growable **private scratch
`MTLBuffer`** — same rounding as the oracle's `B_dq.to(dtype)`; (2) a shape-cached
`MPSMatrixMultiplication` `A[M,K]·B_dq[N,K]ᵀ` (row-major, `transposeRight=YES`); (3) an optional
`out[m,n] += bias[n]` epilogue kernel. The single sync is the structural win over
dequant+`F.linear`, which pays the cross-queue round trip twice.

- **bf16 was excluded by the router at M3:** `MPSMatrixMultiplication` hard-asserts on anything
  but fp32/fp16/int8/int16 (probed on macOS 26.4.1: "Input data type must be one of
  MPSDataTypeFloat32, MPSDataTypeFloat16, MPSDataTypeInt8, or MPSDataTypeInt16"), so bf16 kept
  the dequant+`F.linear` fallback verbatim. **Phase M5 ([06-bf16-gemm](06-bf16-gemm.md)) lifted this** by routing bf16
  through `MPSGraph` instead; the rest of this section is unchanged.
- Other router guards mirror gemv: K % 32 == 0, power-of-two blocksize ≥ 32, packed-size and bias
  checks; nested absmax is unpacked to plain fp32 absmax before routing, unchanged.
- Parity: native asserted via spy incl. ±bias/±nested-absmax; fp32-vs-MPSMatMul accumulation stays
  within the documented 1e-5 atol at the calibrated K ≤ 256. (The one tolerance trip found during
  M3 was in the **pure-torch** fallback composition at K=256/M=4, so the graceful-fallback test
  pins K=64.)
- Wall-clock vs the dequant+`F.linear` fallback (nf4/bs64, N=K=4096, 30 iters): fp16 **2.5x**
  (M=8), **1.5x** (M=64, M=512), **1.08x** (M=2048); fp32 **1.6x/1.5x** (M=8/64), **1.1x** (M=512),
  **~1.0x** (M=2048). The win is the single sync + a much faster chunked dequant at small/medium M;
  ~flat at M=2048 where the GEMM itself dominates and MPSMatMul ≈ `F.linear`'s GEMM. Bench:
  `benchmarks_wip/bench_gemm_baseline.py`.

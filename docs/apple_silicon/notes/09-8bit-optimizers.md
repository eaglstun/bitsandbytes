# Phases O1–O2: 8-bit blockwise optimizers (pure-torch default, then native adam + lion)

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Phase O2 — native fused kernel (adam + lion)

`optimizer_update_8bit_blockwise` now runs through a fused hand-written Metal kernel on mps
for **adam** (2-state) and **lion** (1-state); every other optimizer (momentum, rmsprop,
adagrad, ademamix) falls back to the Phase-O1 pure-torch `default` impl, which stays the
parity oracle. Kernel design (`csrc/mps_kernels.metal::optimizer_update_8bit_blockwise_*`,
fp32/fp16/bf16 variants): one threadgroup of 256 threads per state block (blocksize is fixed
at 256 by the op contract); each thread dequantizes its state element (`qmap[code] * absmax`),
applies the optimizer update in fp32, then the block requantizes in place — `simd_max` +
threadgroup reduction for the NEW per-block absmax (device-scope barrier orders the in-place
absmax read→write), midpoint binary search into the 256-entry qmap for the new code (same
full-block reciprocal-multiply / tail-block direct-divide asymmetry as `quantize_blockwise`).
Scalar derivations torch performs in double (1−β, adam bias corrections, −lr/correction1,
the decoupled weight-decay factor) are computed host-side in double and passed as fp32, so
the kernel sees exactly the scalars the oracle's torch kernels see.

- **Parity (5 steps, n=4096, vs the cpu reference kernel):** adam fp32 max abs diff ≤1.2e-7
  across p/state/absmax; lion fp32 p **bit-exact**, state ≤2e-9. fp16/bf16 inside the
  documented loose tolerances. Negative control verified: a deliberate ×1.1 on the adam
  p-update (and separately on lion) FAILS the fp32 native-fused parity test (fp16/bf16
  tolerances do not catch it — fp32 is the gate, as in Phase O1).
- **Speedup:** 4096×4096 adam fp32, 1.46 ms/iter native vs 7.93 ms/iter O1 pure-torch
  default → **5.4x** (the default pays multiple torch quant/dequant round-trips per step;
  the native path is one command buffer, one sync).
- **Tests:** `TestOptimizer8bitBlockwiseParity::test_optimizer_8bit_native_fused` asserts the
  native route via a monkeypatch spy (hard requirement under `BNB_MPS_REQUIRE_NATIVE=1`);
  `test_optimizer_8bit_unsupported_uses_fallback` pins that momentum/rmsprop/adagrad/ademamix
  never touch the native kernel and still match the oracle.
- **Phase O3 (next):** extend the kernel's `optimizer_id` switch to momentum/rmsprop/adagrad/
  ademamix (ademamix needs the stacked `state1=[m1,m2]` / 2-D `absmax1` layout).

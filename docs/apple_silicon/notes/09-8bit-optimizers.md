# Phases O1–O3: 8-bit blockwise optimizers on mps

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Phase O1 — device-agnostic pure-torch `default`

`optimizer_update_8bit_blockwise` had no mps or `default` registration, so every 8-bit optimizer
raised `NotImplementedError` on mps. O1 added a `default` registration
(`backends/default/ops.py::_optimizer_update_8bit_blockwise_default`) porting the cpu kernel's
math for adam/lamb, lion, momentum/lars, rmsprop, adagrad and ademamix, re/dequantizing state
through the existing blockwise ops so it runs on any device. It is the fallback for anything the
native kernel does not take, and the arithmetic the native kernel must reproduce.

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

## Phase O3 — native momentum, rmsprop, adagrad and ademamix (2026-12-12)

**Status: complete.** All six optimizers the kernel covers run natively; lamb and lars stay on the
O1 fallback (their updates need norms computed outside a per-block kernel). Measured on an M4 Max,
macOS 27.2.1, torch 2.13.0.

**Kernel.** The update switch gained momentum (coupled weight decay, `state = grad` on step 1),
rmsprop and adagrad (coupled weight decay, `sqrt(s) + eps` denominator; adagrad's accumulator is
undecayed), and ademamix: three states, with `state1` stacked `[m1, m2]` (codes `[2, n]`, absmax
`[2, blocks]`) and each row requantized separately. Every branch follows the cpu oracle's
operation order; the host still precomputes in double the scalars torch computes in double.

**64-bit element count.** O2 passed `n` as `uint32` (`prm.n = (uint32_t)n`), the same truncation
fixed in the per-block quant kernels ([08-fixes](08-fixes.md)). `n` is now 64-bit and the block's
base offset is applied once as pointer offsets; per-element indexing stays block-local `uint`.
`static_assert` pins the 72-byte parameter struct on both the host and the kernel side. Not
exercised above 2^32 elements: that needs 24–40 GB of tensors and a cpu oracle run at that size.
It relies on the same pattern verified for the quant kernels.

**Specialization, and a regression on the way.** The first O3 kernel had one runtime switch over
all six optimizers. A/B against the O2 build (alternating processes, 64 MB `clone()` control flat
at ~0.29 ms) showed it **18% slower for adam and 26% for lion**. The first suspect, 64-bit
per-element indexing, was wrong: moving the 64-bit math to per-block pointer offsets left both
numbers unchanged. The cause was register allocation: the compiler budgets for the largest path
(ademamix's three states), which lowers occupancy for every optimizer. Making the optimizer a
template parameter, one kernel per (optimizer, dtype) and 18 in all, recovered it: adam +4.8% and
lion +1.7% median versus O2, with overlapping ranges (adam O2 1.43–1.56 ms, O3 1.51–1.67 ms). The
residual is within this measurement's noise and is not claimed either way.

**Speed vs the O1 pure-torch default** (n = 4096×4096 fp32, 4 alternating rounds of 20 iters, control
0.31 → 0.28 ms):

| optimizer | native ms [range] | default ms [range] | speedup |
| --- | --- | --- | --- |
| momentum | 0.85 [0.85–1.41] | 3.47 [3.46–3.76] | 4.1x |
| rmsprop | 0.92 [0.90–0.92] | 4.15 [4.13–4.17] | 4.5x |
| adagrad | 0.92 [0.86–0.92] | 3.89 [3.81–3.95] | 4.2x |
| adam | 1.49 [1.44–1.51] | 6.51 [6.47–6.56] | 4.4x |
| lion | 0.85 [0.79–0.87] | 4.60 [4.57–4.62] | 5.4x |
| ademamix | 2.09 [2.08–2.09] | 11.87 [11.83–11.91] | 5.7x |

**Tests.**

- `test_optimizer_8bit_native_fused` now covers all six (a spy proves the native route; per-dtype
  parity vs the cpu kernel). `test_optimizer_8bit_unsupported_uses_fallback` pins lamb/lars.
- `test_optimizer_8bit_native_tail_block` (n = 16·256 + 100): until O3, n was always 4096, an
  exact multiple of the blocksize, so no test reached the partial-block path, and the input helper
  computed `blocks` with floor division.
- **The test runner now feeds a fresh seeded gradient each step.** With one constant gradient and
  zero initial state, the momentum always has the gradient's sign, so `sign(update)` and
  `sign(grad)` are identical and a lion bug swapping them passed every test.
- **The cpu oracle re-quantizes exactly.** The cpu kernel re-quantizes state via
  `quantize_blockwise`; with `libbitsandbytes_cpu` loaded that is the LUT-approximate C kernel
  behind the 26 known failures, which failed 14 of 20 O1 parity cases (all pass without the
  library, which is how O1 was validated). A test fixture routes that one step through the exact mps
  `quantize_blockwise`, so the oracle is the same with or without the library.
- **Sabotage suite.** Ten deliberate kernel bugs, built with `make -B` and run against the fp32
  native and tail tests: each optimizer's update, momentum's step 1, the coupled-decay sign,
  ademamix `m2`'s beta and its offset into the stacked state, and a dropped tail element. All ten
  fail. Two earlier misses were not test gaps. One was a stale build: GNU Make 3.81 on macOS has
  one-second timestamps, so an edit right after a build was skipped. The other was an "extra tail
  element" sabotage that only writes past `n`, which no value comparison can see.
- Two `test_optim.py` tests that skipped mps as "8-bit optimizers are not implemented" now run:
  the fork's Lion8bit weight-decay test, and upstream's closed-form AdamW8bit/AdEMAMix8bit
  single-step check. All 8 mps cases pass.

`test_mps_parity.py`: 395 passed, the same 26 known failures as main. `test_optim.py -k "8bit and
mps"`: 64 passed, 10 skipped (`skip_zeros` runs on xpu only, for every device).

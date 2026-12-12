# MPS backend status

What is true **now** for the `mps` device in this fork: how each op routes, what runs natively,
the test contract, and the known gaps. How each piece was built and measured, including every
benchmark, is in the [engineering record](#engineering-record). The completed implementation
specs are in [`plans/`](plans/). User-facing install and overview: [`README.md`](README.md).

Re-verify against `bitsandbytes/_ops.py` and `bitsandbytes/backends/mps/ops.py` before trusting
this after a rebase.

**Current baseline** (2026-12-12; macOS 27.2.1, torch 2.13.0, Apple Silicon; source build,
`BNB_MPS_REQUIRE_NATIVE=1`): `tests/test_mps_parity.py` **407 passed, 26 failed**. All 26 are
known and expected; see [Testing traps](#testing-traps).

---

## How an op resolves on `mps`

Three tiers, checked in order by the torch dispatcher:

1. **`mps` registration** (`bitsandbytes/backends/mps/ops.py`). Each op picks among three
   implementations in a **measured, per-op order** (table below): the **native Metal kernel**
   (when `libbitsandbytes_mps.dylib` + `bitsandbytes.metallib` loaded and passed the load-time
   buffer-contract check, and the op's shape/dtype guards accept the call); the **Hugging Face
   Hub kernel** (`kernels-community/bitsandbytes-mps`, only on macOS ≥ 26 with the `kernels`
   package installed, and only for the shapes it supports); and **pure PyTorch** on mps tensors.
2. **`default` registration** (`bitsandbytes/backends/default/ops.py`): pure PyTorch,
   device-agnostic, running on mps through PyTorch's own MPS kernels.
3. **Nothing registered**: `NotImplementedError` at call time. As of 2026-12-12 no op is in this
   tier on mps: all 20 `bitsandbytes::` ops have an `mps` or `default` kernel.

**Routing on mps** (measured on macOS 27.2.1 with the Hub kernel installed;
[10-hub-vs-native](notes/10-hub-vs-native.md)). The rule: prefer the Hub kernel or pure torch over
native only where it is faster **and** bit-exact against the reference.

| Op | Order | Why |
| --- | --- | --- |
| `quantize_4bit` NF4, even element count | Hub → native → torch | Hub bit-exact, 2.6–8.4x faster |
| `quantize_4bit` NF4 odd count, or FP4 | native → torch (never Hub) | Hub FP4 rounds ±0.6667 to ±0.5; Hub odd-count padding nibble differs |
| `dequantize_4bit` | Hub → native → torch | Hub bit-exact for NF4 and FP4, 1.6–9.7x faster |
| `dequantize_blockwise` ≤ 2²¹ elements | torch | beats native even uncompiled; cuts double-quant `Linear4bit` forwards 11–17% |
| `dequantize_blockwise` > 2²¹, `.out` | native → torch | native wins above the crossover |
| `gemv_4bit` | native → Hub → torch | Hub ~3x faster at batch 1 but outside the parity tolerances |
| everything else native | native → (Hub) → torch | unchanged |

---

## Op-by-op matrix

Parity = max deviation vs the CPU oracle with seeded inputs (see [Tolerances](#tolerances)).

| Op (`bitsandbytes::…`)            | `mps` reg?                     | Path that runs here                  | Parity vs CPU oracle                               |
| --------------------------------- | ------------------------------ | ------------------------------------ | -------------------------------------------------- |
| `quantize_blockwise`              | ✅ **native Metal** (P2)       | hand-written kernel (fallback avail) | codes **bit-exact**, absmax **bit-exact**          |
| `dequantize_blockwise`            | ✅ **native Metal** (P3)       | native > 2²¹ elements; pure torch below (see Routing) | **bit-exact** all dtypes/blocksizes                |
| `dequantize_blockwise.out`        | ✅ **native Metal**            | same kernel, writes into `out` ([08-fixes](notes/08-fixes.md))  | **bit-exact** all dtypes/blocksizes                |
| `quantize_4bit`                   | ✅ **native Metal** (P3)       | Hub for NF4/even count; native otherwise (see Routing) | packed nibbles **bit-exact**, absmax **bit-exact** |
| `dequantize_4bit` (+`.out`)       | ✅ **native Metal** (P3)       | Hub when available; native otherwise (see Routing) | **bit-exact** all dtypes/blocksizes                |
| `gemv_4bit` (+`.out`)             | ✅ **native Metal** (M2)       | fused dequant+dot kernel ([04-gemv-gemm](notes/04-gemv-gemm.md))     | within per-dtype [tolerances](#tolerances); fallback avail   |
| `gemm_4bit`                       | ✅ **native Metal** (M3/M5)    | dequant→scratch + MPSMatMul/Graph    | within per-dtype tolerances, **all 3 dtypes**      |
| `gemm_4bit_backward`              | ✅ **native Metal** (M6)       | fused dequant + matmul ([07](notes/07-fused-backward.md)) | **bit-exact** vs the fallback, all 3 dtypes        |
| `int8_linear_matmul` (+`.out`)    | ❌ → `default`                 | fp32 matmul on MPS                   | exact (int32)                                      |
| `int8_vectorwise_quant`           | ❌ → `default`                 | pure-torch on MPS                    | exact (incl. outlier extraction, threshold=6)      |
| `int8_vectorwise_dequant`         | ❌ → `default`                 | pure-torch on MPS                    | exact                                              |
| `int8_mm_dequant`                 | ❌ → `default`                 | pure-torch on MPS                    | exact                                              |
| `int8_scaled_mm`                  | ❌ → `default`                 | composition of the above             | exact                                              |
| `int8_mixed_scaled_mm`            | ❌ → `default`                 | composition of the above             | covered via components                             |
| `int8_double_quant`               | ❌ → `default` (new, [08-fixes](notes/08-fixes.md))       | pure-torch on MPS                    | exact vs cpu; hand-computed values                 |
| `optimizer_update_32bit`          | ❌ → `default`                 | pure-torch on MPS                    | exact (incl. lion + weight_decay since #1992; [08-fixes](notes/08-fixes.md))  |
| `optimizer_update_8bit_blockwise` | ✅ **native Metal** (O2–O3)   | fused kernel per optimizer; lamb/lars → pure torch ([09](notes/09-8bit-optimizers.md)) | within per-dtype tolerances; 4.1–5.7x vs pure torch |

**Round-trip reconstruction** (quantize→dequantize on MPS vs same on CPU, seeded randn,
blocksize ∈ {64, 128, 256, 512}, dtypes fp32/fp16/bf16):

- blockwise-int8 (dynamic map): mean abs error ~1e-2 on both devices, **identical** to
  the oracle (codes bit-exact ⇒ reconstruction bit-exact).
- NF4 / FP4: max abs error ~0.55–0.71 and mean ~6e-2 on randn — the expected 4-bit
  quantization error — **identical** on CPU and MPS, including tail (partial-block)
  handling with numel % blocksize ≠ 0.

No "confident garbage" was observed anywhere in the current fallback stack.

---

## Tolerances

Used by `tests/test_mps_parity.py::assert_parity`; per-dtype (rtol, atol), CT2-style
(fp32 tight, halves looser). Measured headroom on this baseline is large — fp32 matmul
divergence is accumulation-order only (≤ ~8e-6 at K ≤ 256); the looser fp16/bf16 bounds
are chosen so the same harness keeps working when native Metal kernels (fast-math,
different accumulation order) replace the fallbacks in Phase 2+.

| dtype | rtol | atol | observed baseline max deviation |
| ----- | ---- | ---- | ------------------------------- |
| fp32  | 1e-6 | 1e-5 | 7.7e-6 (gemv), 3.9e-6 (gemm)    |
| fp16  | 1e-3 | 1e-2 | 0.0                             |
| bf16  | 1e-2 | 4e-2 | 0.0                             |

Additionally:

- **Quantized artifacts (uint8 codes, packed nibbles) must be bit-exact** — a mismatch
  is a wrong bucket, not a rounding difference (`assert_bit_exact`).
- `absmax`/statistics: fp32 tolerance (observed exact — both paths compute absmax in fp32).
- int8/int32 outputs: exact equality.

fp16/bf16 measuring 0.0 today is _not_ an accident to rely on: both matmul fallback
paths dequantize to the activation dtype and run `F.linear`, whose MPS and CPU results
round identically at these small K. Native kernels will not have this property; the
documented tolerances above are the contract.

---

## Known gaps and findings

### Open

- **Batch-1 4-bit inference: the Hub kernel is ~3x faster than native, and native cannot close
  the gap as built.** Every native call synchronizes torch's queue with the dylib's own (the dylib
  links no libtorch, so it cannot use torch's MPS stream), and that fixed cost (~0.15 ms) exceeds
  the Hub GEMV's whole call (~0.11 ms at 4096×4096). The Hub GEMV is not used because it misses the
  parity tolerances. Native still wins for training (batched GEMM, fused backward, 8-bit
  optimizers) and on Macs without the Hub kernel. See [10-hub-vs-native](notes/10-hub-vs-native.md).
- **The per-block quant/dequant kernels were never performance-tuned** (one thread per 256-element
  block, "correct before fast"). Routing works around it where a bit-exact alternative is faster;
  `quantize_blockwise` stays native (it wins at ≥ 4M elements).
- **Upstream bug: the Hub kernel's FP4 `quantize_4bit` is wrong.** It rounds values that belong at
  ±0.6667 down to ±0.5 (10–16% of codes on randn; mean reconstruction error +23%). Upstream
  bitsandbytes uses it on macOS 26+ with `kernels` installed; this fork never routes FP4 to it.

- **N-D input to the int8 row-wise quant.** The `default` `int8_vectorwise_quant` (and so
  `int8_double_quant`) handles 2-D input only (upstream #2062). `MatMul8bitLt` flattens to 2-D
  first, so normal use is unaffected.
- **`dequantize_4bit.out` does no validation.** It computes the result and `copy_`s it into
  whatever `out` it is given, without the dtype/shape checks `dequantize_blockwise.out` has.
- **bf16 `gemm_4bit` with bias differs from the fallback by one ulp on ~25% of elements**
  (double rounding in the bias epilogue; bit-exact without bias). See [06-bf16-gemm](notes/06-bf16-gemm.md).
- **A fixed ~0.15 ms sync per native call**, and a **copy of any input that is not an offset-0
  allocation**. Both measured and kept on purpose; see [05-sync-and-offsets](notes/05-sync-and-offsets.md).
- **The Hub-kernel gate is necessary but not sufficient.** macOS 26 alone doesn't
   enable it; the `kernels` package must be installed. A parity report claiming "MPS
   passes" on a macOS-26 machine may still be testing pure-torch fallbacks (as the July
   audit baseline did). [PORT_PLAN.md §7](plans/PORT_PLAN.md) risk: confirmed, resolved by checking
   `bitsandbytes.backends.mps.ops._kernel` at runtime.

### Resolved

Full write-ups in [08-fixes](notes/08-fixes.md).

- **8-bit optimizers: native on mps (Phases O1–O3).**
  `optimizer_update_8bit_blockwise` used to raise `NotImplementedError`. Phase O1 added a
  device-agnostic `default` registration (`backends/default/ops.py`) porting the cpu
  reference math (adam/lamb, lion, momentum/lars, rmsprop, adagrad, ademamix; decoupled wd for
  adam/lion/ademamix, coupled for momentum/rmsprop/adagrad). Parity vs the cpu kernel: params
  ≤5e-7, state codes bit-exact for fp32/fp16 inputs; bf16 shows rare ±1 quantization-bucket flips
  (2/4096 measured) from 1-ulp cpu↔mps fp32 differences at bucket midpoints. Covered by
  `TestOptimizer8bitBlockwiseParity`. Phases O2–O3 made **momentum, rmsprop, adagrad, adam, lion
  and ademamix native** (one fused kernel per optimizer, 4.1–5.7x over the pure-torch path); lamb
  and lars stay pure torch. See [09-8bit-optimizers](notes/09-8bit-optimizers.md) and the plan,
  [`plans/NEXT_8BIT_OPTIM_PLAN.md`](plans/NEXT_8BIT_OPTIM_PLAN.md).
- **Lion weight decay**: the `default` optimizer applied coupled decay; fixed upstream (#1992 / #1993).
- **`int8_double_quant`**: was CUDA-only, so training an 8-bit layer crashed in backward on mps.
  Filling it exposed an upstream weight-gradient bug (#2112); the fix from upstream #2115 is
  backported.
- **`dequantize_blockwise.out`**: was `NotImplementedError` on mps; now native, writing directly
  into `out` only when that is safe.
- **64-bit element counts**: the four per-block kernels silently produced garbage past 2^32
  elements; fixed, at no measurable speed cost.

---

## Parity harness

`tests/test_mps_parity.py` — mirrors the `tests/test_ops.py` structure and
`tests/helpers.py` parametrization; skips the whole module when
`torch.backends.mps.is_available()` is false.

```bash
pytest tests/test_mps_parity.py -v --tb=short
```

Coverage: quantize/dequantize_blockwise (bit-exactness, parity, round-trip),
quantize/dequantize_4bit (NF4+FP4 × fp32/fp16/bf16 × blocksize {64,128,256,512},
partial-block tail), gemv_4bit, gemm_4bit (± bias, ± nested/compressed absmax),
the int8 op family, optimizer_update_32bit (adam/momentum/rmsprop/lion), and
loud-failure tests pinning the [open gaps](#known-gaps-and-findings) (if a gap op starts working, its test fails,
forcing this document to be updated).

`TestNativeMetalPath` gates the Phase-2 native path: it skips when the native library is
absent, or -- with `BNB_MPS_REQUIRE_NATIVE=1` -- fails hard, so a source-build verification
run cannot silently pass on the fallback. `test_graceful_fallback_when_native_absent` forces
the native handle off and runs the pure-torch path (it currently fails, but on the CPU-oracle
issue, not on the fallback; see [Testing traps](#testing-traps)). The July 2026 baseline, before
any native kernel, is in [00-phase1-audit](notes/00-phase1-audit.md).

---

## Testing traps

- **Expect exactly 26 failures**, and check that they are these:
  - 24 `quantize_blockwise` bit-exactness tests (`TestBlockwise8bitParity::test_quantize_blockwise`
    and `TestNativeMetalPath::test_quantize_blockwise_native_bit_exact`, 12 each);
  - `test_native_partial_block_bit_exact` and `test_graceful_fallback_when_native_absent`.

  None is an MPS bug. The MPS kernel matches an exact float64 reference; the **CPU** kernel used
  as the oracle snaps to a 65536-point LUT before the codebook lookup, so a bit-exact comparison
  against it fails on a handful of values (1 of 1785 and 91 of 65536 in the last two). Any other
  failure is real.
- **That oracle issue leaks into nested-absmax (`compress_statistics=True`) parity tests**, because
  the absmax is itself quantized with `quantize_blockwise`. Quantizing separately on cpu and mps
  can differ by a code or two and look exactly like a matmul bug. **Quantize once and move the
  state across devices.**
- **Always set `BNB_MPS_REQUIRE_NATIVE=1`.** Without it, a native library that fails to load
  silently falls back to pure torch and the suite still passes, testing nothing.
- **Rebuild before testing a kernel change.** `wheel.cmake = false`, so `pip install` never re-runs
  CMake: run `cmake -DCOMPUTE_BACKEND=mps -S . && make` first or you test a stale library.
- **Use `make -B` when editing and rebuilding in a loop.** macOS ships GNU Make 3.81, which
  compares timestamps at one-second resolution: a source edit within a second of the last build
  looks up to date, and make silently keeps the old library. This made a deliberately broken
  kernel pass its tests during O3's sabotage runs.
- **A worktree build needs all three native files.** `libbitsandbytes_mps.dylib` *and*
  `bitsandbytes.metallib` (without the metallib the native path silently does not load), plus
  `libbitsandbytes_cpu.dylib`: without it the CPU oracle falls back to exact pure torch and the
  suite reports **0** failures, which proves nothing.
- **The Hub kernel changes what runs.** With the `kernels` package installed, several ops route to
  the Hub kernel or pure torch before native (see Routing). `TestNativeMetalPath` forces native with
  a fixture; any new native test needs the same, or it silently tests something else. Likewise a
  benchmark's "fallback" arm may be the Hub kernel, not pure torch: check `_get_kernel()`.
- **Benchmarks on a busy machine can reverse an A/B, not just blur it.** Read a large `clone()`
  control before and after, and alternate arm order. The iOS Simulator rendering on the GPU is
  enough to ruin a run. Example: the retraction in [06-bf16-gemm](notes/06-bf16-gemm.md).

---

## Engineering record

How the backend was built, in order. Each note is a dated record of what was measured and
decided, kept verbatim; numbers in them describe the build at the time.

| Note | Covers |
| --- | --- |
| [00-phase1-audit](notes/00-phase1-audit.md) | July 2026 baseline before any native kernel: what ran, the original csrc stubs |
| [01-quant-kernels](notes/01-quant-kernels.md) | Phases 2–3: native quantize/dequantize, bit-exactness, the buffer-contract guard |
| [02-packaging](notes/02-packaging.md) | Shipping the dylib + metallib in the wheel |
| [03-matmul-spike](notes/03-matmul-spike.md) | Phase M1: 4-bit matmul baseline and the fused-kernel vs MPSMatMul decision |
| [04-gemv-gemm](notes/04-gemv-gemm.md) | Phases M2–M3: fused `gemv_4bit`, `gemm_4bit` via `MPSMatrixMultiplication` |
| [05-sync-and-offsets](notes/05-sync-and-offsets.md) | Phase M4: the per-call sync tax and the offset-0 input copy |
| [06-bf16-gemm](notes/06-bf16-gemm.md) | Phase M5: bf16 `gemm_4bit` via MPSGraph, end-to-end CogView4-6B numbers |
| [07-fused-backward](notes/07-fused-backward.md) | Phase M6: `gemm_4bit_backward` |
| [08-fixes](notes/08-fixes.md) | Resolved findings: Lion, `int8_double_quant`, `dequantize_blockwise.out`, 64-bit counts |
| [09-8bit-optimizers](notes/09-8bit-optimizers.md) | Phases O1–O3: 8-bit blockwise optimizers, native for six optimizers |
| [10-hub-vs-native](notes/10-hub-vs-native.md) | Native vs the Hub kernel vs pure torch: measurements, the Hub FP4 bug, the routing change |

Completed specs: [`plans/PORT_PLAN.md`](plans/PORT_PLAN.md) (the overall port) and
[`plans/NEXT_MATMUL_PLAN.md`](plans/NEXT_MATMUL_PLAN.md) (the 4-bit matmul phases) and
[`plans/NEXT_8BIT_OPTIM_PLAN.md`](plans/NEXT_8BIT_OPTIM_PLAN.md) (the 8-bit optimizers).

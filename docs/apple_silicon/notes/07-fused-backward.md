# Phase M6: the fused backward, `gemm_4bit_backward`

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

**Status: correctness complete; end-to-end numbers below.**

[06-bf16-gemm](06-bf16-gemm.md) closed the last dtype gap in the forward and, in doing so, made the remaining asymmetry
obvious: **`MatMul4Bit.backward` never called `gemm_4bit` at all.** It computed
`grad_A = grad_output @ dequantize_4bit(B)` inline in Python — a native dequant on our private
queue (wait), handed to torch, then a matmul on torch's queue (wait). Two cross-queue round trips
per `Linear4bit` per step, on a stage that is ~48% of a CogKit QLoRA step. Every phase from M3
through M5 optimised the half of the step that was already the faster half.

This was verified by spy before any code was written, not inferred from reading: a bf16
`Linear4bit` fwd+bwd reported **forward = 1 native call, backward = 0**.

**The new op.** `bitsandbytes::gemm_4bit_backward(grad_output, B, shapeB, absmax, blocksize,
quant_type, ...)` returns `grad_A[..., K] = grad_output[..., N] · B_dq[N, K]`. Note the inner
dimension is **N**, not K. Its `default` kernel is exactly the composition it replaces, so every
non-MPS device gets the op for free and the fused kernel has an oracle to be checked against.

**Why this orientation is cheap.** `dequantize_4bit` already emits `B_dq` as `[N, K]`, which is
precisely what `grad_A` wants — so the backward needs **no transpose** where the forward does
(`transposeRight:NO` for `MPSMatrixMultiplication`; no `transposeTensor` node for the bf16
`MPSGraph`). There is also no bias: `grad_bias` is `grad_output.sum(0)`, computed in Python and
never routed here.

The C side is not a second implementation. `bnb_mps_gemm_4bit` and `bnb_mps_gemm_4bit_bwd` are
both thin `extern "C"` shims over one `gemm_4bit_common(..., bool backward)` body, so the chunked
dequant, the private scratch, the shape caches, the profiling hooks and — critically — the
one-command-buffer / one-commit / one-wait discipline are literally the same code in both
directions. The orientation flows through as three expressions (`lhs_cols`, `res_cols`,
`transposeRight`) and one cache-key bit.

**Numerics: bit-exact, with nothing to caveat.** The forward's one-ulp deviation came entirely
from the bias epilogue double-rounding ([06-bf16-gemm](06-bf16-gemm.md)); the backward has no bias, so there is no such
term. The fused kernel reproduces `dequant + torch.matmul` **bit-exactly** at every shape tested,
asserted with `torch.equal` in `test_gemm_4bit_backward_native` across fp32/fp16/bf16 × nf4/fp4 ×
±nested-absmax. End to end this is pinned by
`test_linear4bit_bf16_autograd_is_unchanged_by_the_native_paths`: with `bias=False` a whole
`Linear4bit` fwd+bwd is **bit-identical** with the native paths on and off; with `bias=True` only
the *forward* differs and the gradient merely inherits that one ulp. The fused backward adds no
deviation of its own.

**A trap found while writing the tests, which applies to [04-gemv-gemm](04-gemv-gemm.md)'s forward test too.** The new
backward test first failed at `compress_statistics=True` + fp32, and the fused kernel was not the
cause — it was bit-exact against the on-device `dequant + torch.matmul` (deviation 0.0) in exactly
the failing case. The cause is upstream: with nested statistics the **absmax is itself quantized
with `quantize_blockwise`**, and that is the one op whose CPU kernel is known-approximate (it snaps
to a 65536-point LUT before the codebook lookup — [the 26 standing failures](../MPS_STATUS.md#testing-traps)). For this tensor
it picked a different code for **1 block out of 512**, shifting that block's scale by ~9.3e-4, which
lands in `B_dq` and blows fp32's 1e-5 tolerance. The plain (non-nested) absmax was bit-identical.

So a test that quantizes *independently* on cpu and mps is not really testing the matmul when
`compress_statistics=True`; it is also re-testing a quantizer that is already known to disagree.
`test_gemm_4bit_backward_native` now quantizes once on cpu and moves the state across, making both
sides bit-identical by construction. **`test_gemm_4bit_native` (forward) still quantizes
independently and passes only because its RNG draw happens not to produce a differing code** — it
is one seed away from the same failure, and should be converted the same way when someone next
touches it.

**Gating.** bf16 requires the `bnb_mps_gemm_4bit_supports_bf16` marker as before; every dtype
additionally requires `bnb_mps_gemm_4bit_bwd` to exist, so a dylib predating M6 keeps the old
composition. `BNB_MPS_DISABLE_BF16_GEMM_BWD=1` disables the backward alone, which is what makes
the three-arm measurement below possible against a single binary — a single switch could only
ever have answered "both or neither".

**Wall-clock: `gemm_4bit_backward` alone**, nf4/bs64, CogView4-6B shapes, quiet machine (64 MB
`clone()` control 0.298 → 0.287 ms across the table):

| M    | bf16 (native vs dequant+matmul)          | fp16                    |
| ---- | ---------------------------------------- | ----------------------- |
| 1024 | 1.18–1.31x across the four `(N, K)`      | 1.02–1.18x              |
| 1280 | 1.01–1.20x                               | 1.10–1.15x              |

Slightly better than the forward at the same shapes ([06-bf16-gemm](06-bf16-gemm.md): 0.98–1.16x), which is what the
orientation predicts: no bias epilogue to encode, and no transpose for the GEMM to absorb.

**End to end: CogKit CogView4-6B QLoRA, 512×512, batch 1, three arms, n=6 each.** Arms toggled in
place against one binary via `BNB_MPS_DISABLE_BF16_GEMM` / `..._BWD`, so nothing but the routing
differs. **Half the reps ran the arms in the opposite order**, because with a fixed arm order any
warming across a rep hands the last arm a free win:

| arm                       | forward         | backward        | step             |
| ------------------------- | --------------- | --------------- | ---------------- |
| NEITHER (pre-M5 baseline) | 4.784 ± 0.363 s | 4.340 ± 0.375 s | 9.394 ± 0.716 s  |
| FWD_ONLY (M5)             | 4.130 ± 0.468 s | 4.171 ± 0.435 s | 8.575 ± 0.891 s  |
| **BOTH (M5 + M6)**        | 4.055 ± 0.264 s | **3.638 ± 0.179 s** | **7.960 ± 0.431 s** |

- **BOTH vs NEITHER: forward −15.2%, backward −16.2%, step −15.3%.**
- **M6's own contribution (BOTH vs FWD_ONLY): backward −12.8%, step −7.2%.**

Two built-in noise checks say those are signal. `FWD_ONLY` should not move the backward at all,
and reports −3.9%; `BOTH` should not move the forward relative to `FWD_ONLY`, and reports −1.8%.
So the per-stage noise floor here is ~2–4%, and the −12.8% backward sits three to six times
above it. The backward arm is also the *tightest* in the table (± 0.179 vs ± 0.375 for the
baseline), which is what removing a per-layer cross-queue round trip should do to variance.

The ordering control earned its keep: reversing the arm order moved the same arm's step time by
−0.50 s to +0.64 s, comparable to the effect being measured. It happened to run **against**
`BOTH` in the original order (`BOTH` was last and *slower* there), so the headline was not an
artefact — but that was luck, not design, and a fixed arm order should not be trusted again.

**This supersedes [06-bf16-gemm](06-bf16-gemm.md)'s end-to-end row.** That measurement was two arms at n=4 in a single
fixed order and put the step at −3.7% (overlapping) where this one puts M5's step contribution at
−8.7%. The forward figure held up (−10.6% there, −13.7% here); the step figure did not, which is
exactly the stage where n=4 was called insufficient at the time.

**What is left.** Both directions of the 4-bit matmul are now native for every dtype, so the
remaining per-call cost is the ~0.15 ms fixed sync tax dissected in [05-sync-and-offsets](05-sync-and-offsets.md) — unchanged, and still
gated on either a libtorch-linked extension or `torch.mps.compile_shader`, both re-architectures.
Beyond that the step's remaining time is no longer in `bitsandbytes` at all.

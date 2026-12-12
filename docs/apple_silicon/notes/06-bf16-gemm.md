# Phase M5: `gemm_4bit` in bf16 via MPSGraph

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

**Status: complete and green.** Correctness verified, wall-clock measured (below).

bf16 was the one dtype with no native 4-bit matmul, and it is the dtype the CogKit CogView4-6B
QLoRA lane actually trains in — so on that lane the M3 work did not apply at all. The blocker
was never Metal, only `MPSMatrixMultiplication`, which accepts fp32/fp16/int8/int16 and nothing
else. **`MPSGraph` does have a bf16 matmul.** Probed directly on macOS 26.5 / M4 Max before any
code was written: `matrixMultiplicationWithPrimaryTensor:` on `MPSDataTypeBFloat16` builds,
runs, and returns the exact expected value.

The M3 structure is unchanged — chunked dequant into a private scratch buffer, then GEMM, then
optional bias epilogue, all on **one command buffer / one commit / one blocking wait**. Only the
middle step differs: bf16 encodes a shape-cached `MPSGraph` (`get_gemm_graph_bf16`) onto an
`MPSCommandBuffer`, where fp32/fp16 keep the shape-cached `MPSMatrixMultiplication`. The Metal
kernels needed no new code, only two instantiations of the existing `T`-templated macros
(`dequantize_4bit_chunked_bf16`, `gemm_bias_add_bf16`) — `bfloat` was already in use by the M2
gemv kernels.

Three things were probed before committing to the design, because each would have sunk it:

1. **Oversized buffers.** `MPSGraphTensorData initWithMTLBuffer:shape:dataType:` accepts a
   buffer larger than the shape requires and reads only the leading elements. This is not an
   edge case: torch's caching allocator hands out oversized buffers as the *normal* case, so a
   strict-size requirement would have meant a copy on every call.
2. **Sharing a command buffer.** `MPSCommandBuffer` conforms to `MTLCommandBuffer`, so our own
   `computeCommandEncoder` for dequant and bias works on it unmodified — the single-sync
   structure survives.
3. **Hazard tracking across the two.** Our compute kernel writes the *private* scratch buffer
   and the graph reads it, on one command buffer, with no explicit barrier. Verified correct at
   the first and last element. (MPSGraph may `commitAndContinue` internally, rolling the root
   command buffer; commit order is preserved regardless, so waiting on the final root also
   waits for anything rolled off. The `BNB_MPS_PROFILE` GPU-time decomposition is the one thing
   that could be skewed by such a split.)

**Known property, inherited from M3: the shape cache is unbounded.** `get_gemm_graph_bf16` keys
on `{M, N, K}` and never evicts, exactly like M3's `get_gemm` cache of `MPSMatrixMultiplication`
objects. For training that is free — M is fixed by the config and a transformer repeats a handful
of `{N, K}` — but a long-running inference server with a varying sequence length would accumulate
one compiled graph per distinct M, and an `MPSGraph` is a heavier object to leak than an
`MPSMatrixMultiplication`. Left as-is deliberately rather than bounding one cache and not the
other; if it ever matters, both want the same LRU.

**Router gating.** bf16 requires the new `bnb_mps_gemm_4bit_supports_bf16` capability symbol,
not just `bnb_mps_gemm_4bit`. Without it, a dylib built before M5 would be handed `dtype_flag=2`
and would fall through to `elsize = 4` / `MPSDataTypeFloat32` — reading a bf16 scratch as fp32
and returning silent garbage. Old dylib, new Python, no crash: exactly the failure mode worth a
symbol.

**`BNB_MPS_DISABLE_BF16_GEMM=1`** forces the dequant+`F.linear` fallback for bf16 with the native
build otherwise intact. It exists so the path can be A/B'd in place — the end-to-end table above
was produced by toggling this between runs of the same binary and config, which is the only way to
know the difference is the GEMM and not a rebuild, a reinstall, or the weather. A speedup you
cannot switch off is a speedup you cannot verify.

**Numerics.** Without bias the native bf16 path reproduces the dequant+`F.linear` fallback it
replaces **bit-exactly** — asserted by `torch.equal` in
`test_gemm_4bit_bf16_is_native_and_matches_the_fallback`, which is the assertion with teeth
here. With bias the two can differ: the epilogue computes `(bfloat)(gemm + bias)` on an already
bf16-rounded GEMM result where `F.linear` rounds once, so the error is one ulp of the *pre-add*
magnitude. Wherever bias largely cancels the GEMM result that is several ulp of the much smaller
output, which is why the biased case is held to the documented CPU parity tolerance rather than
a relative-to-output bound. (A first draft of the test used exactly such a bound and failed —
correctly. The kernel was fine; the tolerance was the wrong shape.) bf16 is also now part of the
`test_gemm_4bit_native` parametrized sweep across nf4/fp4 × ±bias × ±nested-absmax.

Quantified at the CogKit shapes (M=1024, each of the four `(N, K)`): **without bias, bit-exact at
every one, K=16384 included.** With bias, ~25% of output elements differ, always by exactly one ulp
— which is what a double rounding does to uniformly distributed values. CogView4's linears are
`bias=True`, and across 28 layers this is visible end to end: the QLoRA loss sequence is otherwise
identical between the two arms (1.12, 1.36, 1.32, 1.32) and deterministic within each, but the one
high-loss outlier step reads **5.56 on the fallback and 5.59 native**, a 0.5% shift on a step whose
loss is 4x the others. This is the same epilogue design fp32/fp16 have shipped with since M3, so it
is left alone rather than made inconsistent across dtypes; eliminating it would mean an fp32 output
scratch so the bias adds before the single rounding.

**Wall-clock.** Measured on a quiet M4 Max (macOS 26.5, torch `2.15.0a0+gitf6df965`), 30 iters /
8 warmup, with a 64 MB `clone()` control read before and after each table (0.300 → 0.287 ms, i.e.
~427 GB/s and stable, so each table is internally comparable). An earlier attempt the same day was
discarded entirely: the machine sat at load average 200–298 under a runaway editor file-scan, where
plain torch bf16 `F.linear` read 3.0 TFLOP/s — about a tenth of this GPU — and *the sign of some
comparisons flipped*. See the retraction below for how badly.

M sweep, `gemm_4bit` native vs the dequant+`F.linear` fallback, nf4/bs64, N=K=4096:

| M    | bf16       | fp16   | fp32   |
| ---- | ---------- | ------ | ------ |
| 8    | **2.09x**  | 2.16x  | 1.22x  |
| 64   | **1.94x**  | 1.94x  | 1.04x  |
| 512  | **1.09x**  | 1.80x  | 1.24x  |
| 2048 | **1.03x**  | 0.96x  | 0.93x  |

bf16 traces the same curve M3 found for fp16: a large win where the fixed ~0.15 ms sync tax is a big
share of a small op, converging to break-even once the GEMM dominates. At the CogView4-6B shapes
(M=1024/1280 × the four `(N, K)` of qkv/out/mlp-in/mlp-out) bf16 lands between **0.98x and 2.11x,
mostly 1.0–1.16x** — the training lane sits in the flat part of the curve, not the steep part.

**End-to-end: CogKit CogView4-6B QLoRA, 512×512, batch 1.** *Superseded by the three-arm n=6
measurement in [07-fused-backward](07-fused-backward.md) — the forward figure held, the step figure did not.* Four runs per arm, alternated, toggled
in place with `BNB_MPS_DISABLE_BF16_GEMM` (identical binary and config, so nothing else can drift):

| stage           | fallback (mean, range)   | native (mean, range)     | delta      | ranges overlap? |
| --------------- | ------------------------ | ------------------------ | ---------- | --------------- |
| **forward**     | 4.418 s [4.196–4.646]    | **3.950 s [3.754–4.181]**| **−10.6%** | **no**          |
| backward        | 3.963 s [3.863–4.183]    | 4.111 s [3.919–4.433]    | +3.7%      | yes             |
| **step**        | 8.651 s [8.338–9.098]    | **8.329 s [7.956–8.860]**| −3.7%      | yes             |
| memory_reserved | 17.39 GB [17.05–18.05]   | 16.43 GB [16.18–17.18]   | −5.5%      | yes             |

Read this carefully, because the honest claim is narrower than the headline:

- **Forward is the real result: −10.6%, with no overlap between the two arms' ranges across 4+4
  runs.** That is the only stage `gemm_4bit` touches, and it is the only one that separates.
- **Backward's +3.7% is noise**, and must be: `MatMul4Bit.backward` never calls `gemm_4bit` (verified
  by spy, not by reading — a bf16 `Linear4bit` fwd+bwd gives *forward = 1 native call, backward = 0*).
  A stage this path cannot reach moving by 3.7% is a direct measurement of the run-to-run noise floor.
- **Step time −3.7% overlaps** and is therefore suggestive, not established. At n=2 it looked like a
  clean −7% with no overlap; two more runs per arm dissolved that. The forward win is real and the
  backward noise is comparable in size, so it partly eats the step-level gain.
- The ~1 GB of `memory_reserved` is a plausible side effect — the fallback materializes a full `B_dq`
  torch tensor per layer through the caching allocator, where the native path reuses one private
  scratch `MTLBuffer` outside it — but the arms overlap, and ~134 MB of that scratch is simply
  invisible to torch's accounting rather than saved.

**Retraction.** The pre-code probe recorded during the contended window had `MPSGraph` bf16 at 2.33 ms
against `MPSMatrixMultiplication` fp16 at 3.84 ms (1024×2560×2560) and was written up as a lead that
fp32/fp16 might want MPSGraph too. Re-run on the quiet machine: **1.183 ms vs 1.081 ms — MPSMatrix-
Multiplication is slightly faster, and the ratio reversed.** There is no case for moving fp32/fp16 onto
MPSGraph. Both numbers were ~2x slower under contention *and* their ordering flipped, which is the
cleanest available demonstration that a contended benchmark is not merely imprecise but can be
directionally wrong.

**What this does NOT cover: the backward pass.** `MatMul4Bit.backward` computes
`grad_A = grad_output @ dequantize_4bit(B)` in Python and never calls `gemm_4bit` at all — so it
still pays two syncs and a full weight dequant, and none of M3 or M5 reaches it. In the CogKit
QLoRA profile backward is 4.03 s of an 8.52 s step, comparable to forward. A fused
`gemm_4bit_backward` (same dequant scratch, `transposeRight:NO`, one command buffer) is the
obvious next phase and is not started.

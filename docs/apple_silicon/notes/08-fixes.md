# Resolved findings

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Lion weight decay (resolved upstream)

**Lion weight-decay semantics — RESOLVED (was a cross-backend divergence).** The
harness caught this in Phase 1 (originally a strict `xfail`): the `default` kernel
used on **mps** applied **coupled** decay for lion (`g += p * weight_decay`, LION
wrongly included in the coupled group), while the `cpu` and CUDA kernels applied
**decoupled** decay (`p *= 1 - lr*weight_decay`) per the Lion paper — the `default`
backend was the outlier, a real upstream bug affecting every device on the default
optimizer path (mps included). **Fixed upstream (#1992 / #1993):** the default
backend now excludes LION from the coupled fold and applies decoupled decay, so mps
and the cpu oracle agree. The former xfail is now the passing regression test
`test_lion_weight_decay_decoupled_parity`.

## `int8_double_quant` and the LLM.int8() weight-gradient bug

**`int8_double_quant` — gap closed, and it hid an upstream gradient bug.** It was CUDA-only,
so on mps (and cpu) it raised `NotImplementedError`. That was not cosmetic: `MatMul8bitLt`
calls it whenever the int8 weight itself trains, so `Linear8bitLt(has_fp16_weights=True)`
**crashed in backward on mps** (frozen-weight use never calls it, which is why "LLM.int8()
works on mps" looked true). There is now a pure-torch `default` registration, a direct port
of the CUDA one (which is pure torch apart from the row-wise op). It covers mps and cpu.
Filling the gap exposed an **upstream bug** (bitsandbytes-foundation/bitsandbytes#2112):
since the LLM.int8() refactor (#1401, Dec 2024) `MatMul8bitLt.backward` has paired the
*row*-quantized `grad_output` with *column* scales, so the weight gradient is ~23% off on
every device (0.2338 relative error vs an fp32 reference; 0.0075 with the matching tensor,
measured identical on cpu and mps). Filling the gap without fixing that would have turned a
loud crash into silently wrong training, so the fix from upstream PR #2115 (open) is
backported **verbatim**, keeping the next upstream sync conflict-free.
`test_linear8bitlt_trains_with_fp16_weights` checks the gradient against fp32 and fails at
~26% with the backport reverted. N-D input is not supported because the default
`int8_vectorwise_quant` underneath does not handle it (upstream #2062); `MatMul8bitLt`
flattens to 2-D first. A zero column divides by zero exactly as on CUDA.

## `dequantize_blockwise.out`

**`dequantize_blockwise.out` — gap closed.** It used to raise `NotImplementedError` on mps
(only cuda/xpu registered the `.out` overload), so `F.dequantize_blockwise(..., out=buf)`
crashed. It now runs the same native kernel as the non-`out` op, with CUDA's dtype/shape
checks and messages. The kernel writes **directly into `out`** only when `out` is fp32,
contiguous and at storage offset 0; any other `out` (fp16/bf16, a view, a transpose) is
filled from an fp32 temporary via `copy_`, because a view's `data_ptr()` is not an
`MTLBuffer` and passing it would crash the process ([05-sync-and-offsets](05-sync-and-offsets.md)). That routing is pinned by
`test_dequantize_blockwise_out_pointer_routing`, which spies on the native call; a
sabotaged build that never writes directly fails it. Without the native library the
overload falls back to pure torch. (Upstream PR #2181 adds a pure-torch `default` for this
overload; the `mps` registration here takes precedence over it.)

## 64-bit element counts in the per-block kernels

**The four per-block kernels were 32-bit past 2^32 elements — fixed.** `quantize_blockwise`,
`dequantize_blockwise`, `quantize_4bit` and `dequantize_4bit` took `int64_t n` at the C
boundary, then passed `(uint32_t)n` to the kernel, which also computed
`uint start = block_id * blocksize`. Past 2^32 elements that silently produced garbage (no
error): at n = 2^32 + 256 the kernel saw n = 256, every later block returned early, and the
last blocks' wrapped `start` overwrote elements 0–255 with the wrong scale. Measured on the
old build at that size: essentially every output wrong in all four ops. Now `n` is passed
as `ulong` and each block's base offset is 64-bit; the per-element loops stay block-local
`uint` (a block never exceeds `blocksize`), so the inner loops pay no emulated 64-bit math.
`dequantize_4bit` shifts by `start`'s parity so odd blocksizes still pick the right nibble.
Verified: all four ops exact at n = 2^32 + 256 (periodic codes × a `2^(block % 7)` scale, so
a wrapped index lands on a wrong scale; output pre-filled with NaN so a skipped element
can't pass). The 2^31–2^32 range was already correct (unsigned). The fused gemv, chunked
dequant and bias-add kernels were always 64-bit (`ulong` flat index) and unaffected.
**Two traps when testing at this size:** PyTorch's own MPSGraph rejects any single dimension
larger than INT_MAX, so build inputs 2-D and flatten with `.view(-1)`; and NF4 `code[7]` is exactly 0.0,
so an all-code-7 input compares equal to zero-filled unwritten memory.
**Perf: neutral.** 16M elements, nf4/bs64, pre-fix (`0df7bfa`) vs fixed build, 8 alternating
rounds of 30 iters on an idle M4 Max, 64 MB `clone()` control 0.27–0.32 ms throughout.
Fixed/pre-fix median ratio: `quantize_4bit` 1.03, `dequantize_4bit` 0.98,
`quantize_blockwise` 0.99, `dequantize_blockwise` 1.01; every range overlaps the other arm's,
and the control itself moved 1.03. A first attempt was discarded: with three iOS Simulators
rendering on the GPU the same control swung 0.6–8.6 ms.

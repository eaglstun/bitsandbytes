# bitsandbytes on Apple Silicon (Metal / `mps`)

Native Metal kernels for Apple Silicon GPUs behind the PyTorch `mps` backend. **This backend
exists only in this fork** ([eaglstun/bitsandbytes](https://github.com/eaglstun/bitsandbytes)).
Upstream bitsandbytes has no compiled Metal kernels: on `mps` it tries an optional prebuilt
kernel from the Hugging Face Hub (macOS 26+ with the `kernels` package) and otherwise runs
plain PyTorch. This page is the user/developer-facing summary; the executable spec and the
ground-truth parity audit live alongside it (see [Further reading](#further-reading)).

## Status at a glance

- **Native, bit-exact:** 4-bit (NF4/FP4) and 8-bit blockwise **quantize / dequantize** run
  on hand-written Metal kernels, each verified bit-exact against the CPU reference.
- **Native 4-bit matmul:** `gemv_4bit` (the M=1 inference case) runs through a **fused**
  Metal kernel (dequant + dot product in registers, the dequantized weight matrix is never
  materialized) — measured **3.4–6.2x** over the previous dequant+`F.linear` path.
  `gemm_4bit` (general M) runs natively in **fp32, fp16 and bf16**: Metal dequant into a
  scratch buffer, then `MPSMatrixMultiplication` for fp32/fp16 or MPSGraph for bf16
  (`MPSMatrixMultiplication` has no bf16), all in one command buffer. fp16: ~**2.5x** at
  small M, ~1.5x at medium M, **~parity with `F.linear` at large M** (the GEMM itself
  dominates there). bf16: 0.98–2.11x at the CogView4-6B training shapes.
- **Native fused backward:** `gemm_4bit_backward` (QLoRA's `grad_A`) reuses the same dequant
  scratch with one command buffer, in all three dtypes. With the bf16 GEMM, it makes a
  CogView4-6B QLoRA step 15.3% faster than with both switched off (9.39 s → 7.96 s, n=6).
  Numbers: [notes 04–07](notes/04-gemv-gemm.md).
- **Not supported on `mps`:** LLM.int8() and the 8-bit optimizers (see the matrix below).
- **Graceful fallback:** if the native library is not present, the `mps` backend
  transparently uses a pure-PyTorch implementation — nothing hard-crashes.

## Requirements

| Requirement | Minimum                                                                   |
| ----------- | ------------------------------------------------------------------------- |
| macOS       | 14 (Sonoma)+                                                              |
| Hardware    | Apple Silicon (M1 or newer)                                               |
| PyTorch     | >= 2.6 with MPS (`torch.backends.mps.is_available()` → `True`)            |
| Build only  | CMake >= 3.31.6, Python >= 3.10, Xcode command line tools (`xcrun metal`) |

## Install / build

`pip install bitsandbytes` installs **upstream** from PyPI, which does not contain these
kernels. Build this fork from source:

```bash
git clone https://github.com/eaglstun/bitsandbytes.git && cd bitsandbytes/
cmake -DCOMPUTE_BACKEND=mps -S .          # in-source: metallib lands next to the dylib
cmake --build . --config Release          # -> bitsandbytes/libbitsandbytes_mps.dylib + bitsandbytes.metallib
pip install -e . --no-build-isolation
python -c "from bitsandbytes.backends.mps import ops; print(ops._native_available())"  # True = native active
```

The build is two steps on purpose: `pyproject.toml` sets `wheel.cmake = false`, so the pip
step only packages what is already built and never re-runs CMake. Skip the CMake step after
changing a kernel and you are testing a stale library. A wheel built from this checkout
(`pip wheel . --no-build-isolation`) does include both native artifacts ([02-packaging](notes/02-packaging.md)).

Build it in-source (`-S .`, build dir at the repo root) so the compiled
`bitsandbytes.metallib` lands next to `libbitsandbytes_mps.dylib` in the `bitsandbytes/`
package directory, where the loader (via `dladdr`) expects it. Set `BNB_MPS_METALLIB` to
override the metallib path if needed.

## Supported-op matrix (`mps`)

| Operation                                            | On `mps`              | Notes                                                                                            |
| ---------------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------ |
| `quantize_blockwise` (8-bit)                         | ✅ native Metal       | bit-exact vs CPU; pure-torch fallback                                                            |
| `dequantize_blockwise` (8-bit)                       | ✅ native Metal       | bit-exact vs CPU; pure-torch fallback                                                            |
| `quantize_4bit` (NF4/FP4)                            | ✅ native Metal       | packed nibbles + absmax bit-exact; fallback                                                      |
| `dequantize_4bit` (NF4/FP4)                          | ✅ native Metal       | bit-exact vs CPU; fallback                                                                       |
| `gemv_4bit` (M=1 inference)                          | ✅ native Metal       | fused dequant+dot kernel, 3.4–6.2x vs dequant+linear; fallback                                   |
| `gemm_4bit` (general M)                              | ✅ native             | dequant + `MPSMatrixMultiplication` (fp32/fp16) or MPSGraph (bf16); large-M ≈ `F.linear`         |
| `gemm_4bit_backward` (QLoRA `grad_A`)                | ✅ native             | fused dequant + matmul, fp32/fp16/bf16; fallback                                                 |
| LLM.int8() (`int8_*` ops)                            | ❌ not supported      | `int8_double_quant` raises `NotImplementedError`; no native int8 path                            |
| 8-bit optimizers (`optimizer_update_8bit_blockwise`) | ❌ not supported      | raises `NotImplementedError` on `mps`                                                            |

Legend: ✅ native Metal kernel · 〰️ functional but unfused/unoptimized · ❌ not supported.

### Native vs fallback vs unsupported

- **Native (Metal):** the four quant/dequant ops plus the 4-bit matmuls (forward and backward) above. When
  `libbitsandbytes_mps.dylib` + `bitsandbytes.metallib` are present and the load-time
  buffer-contract check passes, these dispatch to hand-written Metal kernels (the fp16/fp32
  `gemm_4bit` additionally routes through `MPSMatrixMultiplication`, bf16 through MPSGraph).
- **Fallback (pure-PyTorch):** any native op automatically falls back to a pure-PyTorch
  implementation when the native library is absent (unbuilt source checkout, or a wheel
  without the artifacts), and the matmuls also fall back for shapes/dtypes the native path
  does not accept (K not a multiple of 32, non-power-of-two blocksize). For A/B measurement,
  `BNB_MPS_DISABLE_BF16_GEMM=1` forces the bf16 matmul fallback in both directions and
  `BNB_MPS_DISABLE_BF16_GEMM_BWD=1` in the backward only.
- **Unsupported:** LLM.int8() and the 8-bit optimizers. Do not expect these on `mps` yet.

## Numerics & correctness

Correctness is validated **CPU-as-oracle** (there is no CUDA on a Mac): every native kernel
is compared against the `default` pure-PyTorch implementation. Quantized/packed outputs
(codes, packed nibbles, absmax) are asserted **bit-exact**; float dequant outputs use
documented per-dtype tolerances (and measure bit-exact in practice). The parity harness is
`tests/test_mps_parity.py`; run it on an Apple Silicon Mac with:

```bash
pytest tests/test_mps_parity.py -v
# require the native path (fail if it did not load), e.g. to verify a source build:
BNB_MPS_REQUIRE_NATIVE=1 pytest tests/test_mps_parity.py -v
```

## Known limitations

- **bf16 `gemm_4bit` with bias is not bit-exact against the fallback** — the bias is added
  after the bf16 output is rounded, so ~25% of elements differ by exactly one ulp (double
  rounding). Without bias it measured bit-exact at the CogView4-6B shapes. fp32/fp16 share the same epilogue design
  ([06-bf16-gemm](notes/06-bf16-gemm.md)).
- **Large-M `gemm_4bit` is ~parity, not a win** — at M ≳ 2048 the GEMM itself dominates
  and `MPSMatrixMultiplication` ≈ `F.linear`'s own GEMM. The native win is small/medium M
  and gemv.
- **A fixed ~0.15 ms sync tax per native call** — the native kernels run on their own
  Metal command queue, so each call pays a command-buffer round trip plus a
  `torch.mps.synchronize()`. torch exposes no safe handle to its own MPS stream, so this
  is a documented standing cost (measured breakdown and the full investigation:
  [05-sync-and-offsets](notes/05-sync-and-offsets.md)). It dominates only the smallest calls.
- **Per-call input copy for non-fresh views** — native ops clone any input with
  `storage_offset != 0` (a view's `data_ptr()` is base+offset, not a Metal buffer —
  verified, see [05-sync-and-offsets](notes/05-sync-and-offsets.md)). Steady-state matmul inputs are offset-0, so this
  rarely fires.
- **LLM.int8() and 8-bit optimizers** are not implemented on `mps`.

## Further reading

- [`plans/PORT_PLAN.md`](plans/PORT_PLAN.md) — the full phased implementation spec (completed).
- [`MPS_STATUS.md`](MPS_STATUS.md) — what is true now: per-op status, tolerances, known gaps,
  testing traps, and the index of the engineering record in [`notes/`](notes/).
- [`plans/NEXT_MATMUL_PLAN.md`](plans/NEXT_MATMUL_PLAN.md) — the executable spec for the native 4-bit
  matmul phase (completed in Phases M1–M4; results in [notes 03–05](notes/03-matmul-spike.md)).

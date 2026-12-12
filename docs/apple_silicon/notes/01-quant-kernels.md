# Phases 2–3: native quantize / dequantize kernels

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Phase 2 — first native kernel end to end (`quantize_blockwise`)

**Status: complete and green.** On a source build (`cmake -DCOMPUTE_BACKEND=mps -S . -B . &&
cmake --build . --config Release`), `bitsandbytes::quantize_blockwise` on `mps` runs through a
hand-written Metal kernel and is **bit-exact** vs the CPU oracle (codes AND absmax) across
fp32/fp16/bf16 × blocksize {64,128,256,512}, including partial-block tails. Full suite on the
native build: **199 passed, 1 xfailed**.

### Validation of the pre-existing kernel ([PORT_PLAN.md §7, step 1](../plans/PORT_PLAN.md))

The old `csrc/mps_kernels.metal::quantize` kernel was validated before trusting it. Its scalar
binary-search core (`quantize_scalar<false>`) is **mathematically correct** — reimplemented in
Python and checked against `torch.bucketize` over the dynamic map: 0/200 000 mismatches. **But the
kernel as a whole was the wrong shape for the op**: no per-block absmax, no scaling by absmax, it
never writes `absmax`, and it used an unrelated `NUM_BLOCK=4096` grid-stride loop instead of the
op's `blocksize`. It predates the current op registry. → **Replaced**, not reused.

### The three connected pieces

1. **MSL kernel** (`csrc/mps_kernels.metal`, `quantize_blockwise`): one thread per block — per-block
   absmax (serial reduction), `scaled = clamp(A * 1/max(absmax,1e-38), -1, 1)`, then a
   searchsorted-left over the 255 midpoint bounds of the 256-entry code table (reproduces
   `torch.bucketize(..., right=False)`). One-thread-per-block is the correctness-first shape; a
   SIMD-group parallel absmax reduction is deferred to a perf phase (per the plan's "correct before
   fast" rule). Compiled with **`-fno-fast-math`** (CMake) so division is correctly rounded and no
   FMA contraction occurs — this is what makes bucket selection identical to the CPU oracle.
2. **Dispatch layer** (`csrc/mps_ops.mm`): replaced the `NSLog("Not implemented")` stub with a real
   encode path — cached device/queue/library/pipeline singletons, `commandBuffer` →
   `computeCommandEncoder` → bind buffers → `dispatchThreads` → `commit` → `waitUntilCompleted`.
   Stable `extern "C" bnb_mps_quantize_blockwise(code, A, out, absmax, n, blocksize)`.
3. **Python load path** (`cextension.py` `MpsBNBNativeLibrary` + `get_mps_library()`;
   `backends/mps/ops.py` routing): native when the lib + metallib are present, else today's
   pure-torch fallback. Never hard-crashes when absent.

### Key implementation decisions / surprises

- **Buffer bridging with zero libtorch linkage.** The CMake `mps` target links only Metal/MPS
  frameworks, not libtorch — so the classic ATen `getMTLBufferStorage` include path isn't available.
  Empirically confirmed on this machine that **a torch MPS tensor's `data_ptr()` IS its
  `id<MTLBuffer>`** (probed: cast to `id<MTLBuffer>`, `[buffer length]` == tensor byte size, class
  `AGXG16XFamilyBuffer`). So the `.mm` casts the ctypes-passed `void*` straight to `id<MTLBuffer>`.
  Ruled out along the way: `data_ptr()` is **not** page-aligned (offsets 4032/6272/…), so
  `newBufferWithBytesNoCopy` fails; and it is **not** a CPU-readable unified pointer (reads returned
  garbage), so a memcpy-in/out bridge is impossible. The object-pointer bridge is the only one that
  works from a ctypes lib.
- **Offset-0 requirement.** `data_ptr()` equals the buffer object only for a `storage_offset == 0`
  tensor; a view's `data_ptr()` is `buffer + offset` and would cast wrong. The Python wrapper forces
  fresh, contiguous, offset-0 fp32 buffers (`_ensure_native_buffer`) before the call. Cost: a copy of
  A per call (acceptable, correctness-first; a later phase can avoid it).
- **Cross-queue synchronization.** The kernel dispatches on its own `MTLCommandQueue`, not torch's
  MPS stream. `torch.mps.synchronize()` is called **before** the dispatch (torch's writes to A/code
  materialized) and the `.mm` blocks on `waitUntilCompleted` **after** commit (outputs complete
  before torch reads). This is the "flush first" lesson from the op-graduation playbook, adapted to a
  separate queue.
- **Install-safe metallib load ([PORT_PLAN.md §4](../plans/PORT_PLAN.md)).** The old `get_library()` loaded `bitsandbytes.metallib`
  by CWD-relative path. Now resolved via `dladdr` on a symbol in this dylib → same directory as the
  loaded `.dylib` (both land in `PACKAGE_DIR`), with a `BNB_MPS_METALLIB` env override and a
  CWD-relative last resort.
- **Build layout.** The metallib custom command writes relative paths, so the build must be
  **in-source** (`-B .`, matching the plan's `cmake -S .` recipe) for the metallib and dylib to land
  together in `bitsandbytes/`. An out-of-tree `-B build/` split them. Both files are gitignored.
  **Packaging risk RESOLVED ([02-packaging](02-packaging.md)):** the wheel now ships both the `.metallib` and `_mps.dylib` (see
  [02-packaging](02-packaging.md)).

Phase 3 (below) graduated dequantize_blockwise + the 4-bit ops onto this exact pipe; the 4-bit
matmuls (`gemv_4bit`/`gemm_4bit`) remain the separate, later hard sub-phase.

---

## Phase 3 — remaining quant/dequant ops on native Metal

**Status: complete and green.** On the source build, three more ops run through hand-written Metal
and are **bit-exact** vs the CPU oracle. Full suite on the native build: **293 passed, 1 xfailed**
(with `BNB_MPS_REQUIRE_NATIVE=1`). Order graduated, each with a green parity test before the next:

| Op                     | New registration?                        | Parity vs CPU oracle (native path)                                            |
| ---------------------- | ---------------------------------------- | ----------------------------------------------------------------------------- |
| `dequantize_blockwise` | **yes** (was missing on mps → `default`) | out **bit-exact** (`torch.equal`), fp32/fp16/bf16 × bs {64,128,256,512}       |
| `dequantize_4bit`      | native swap                              | out **bit-exact**, NF4+FP4 × all dtypes/blocksizes incl. odd-numel tail       |
| `quantize_4bit`        | native swap                              | packed nibbles + absmax **bit-exact**, incl. `quant_storage=bf16` reinterpret |

- **Kernels** (`csrc/mps_kernels.metal`): `dequantize_blockwise` (`out[i]=code[A[i]]*absmax[i/bs]`),
  `dequantize_4bit` (high nibble→even index, low→odd; `out[j]=code4[nib]*absmax[j/bs]`), and
  `quantize_4bit` (per-block absmax + searchsorted over the 15 midpoint bounds of the sorted code +
  `order` remap for FP4 + nibble pack). All one-thread-per-block, fp32 internally; the Python wrapper
  casts dequant output to the requested dtype (matching the reference's trailing `.to(dtype)`), which
  is what makes the fp16/bf16 dequant outputs land **bit-exact** rather than merely within tolerance.
- **Tolerances:** integer/packed outputs (codes, packed nibbles, absmax) asserted **bit-exact**
  (`torch.equal` / view-as-uint8 to dodge NaN≠NaN on the bf16 reinterpret); float dequant outputs use
  the Phase-1 per-dtype tolerances (`assert_parity`) but measured bit-exact in practice.
- **Two reference subtleties reproduced (both were latent bugs risks):**
  1. **Tail-block asymmetry.** The reference stores the tail (partial) block's absmax **clamped** to
     1e-38 and scales it by **direct divide** (`A/absmax`), while full blocks store the **raw** max and
     use **reciprocal-multiply** (`A*(1/absmax)`). Under `-fno-fast-math` these differ by up to 1 ulp,
     which can flip a bucket. The Phase-2 `quantize_blockwise` kernel used reciprocal-multiply for all
     blocks and only passed because test tails were non-zero randn — **hardened in Phase 3** to branch
     on `is_tail` for both `quantize_blockwise` and `quantize_4bit`.
  2. **Odd-numel padding nibble.** For odd numel the reference pads `scaled` with `0.0` and
     **quantizes that** (a nonzero NF4/FP4 index), then packs it as the final low nibble. The kernel
     must quantize `0.0` for that slot, not write a literal `0` — caught by the partial-block test (it
     was a real 1-code mismatch until fixed).
- **`dequantize_4bit` also feeds the matmul fallbacks:** routing it native means `gemv_4bit`/`gemm_4bit`
  on mps now dequantize through Metal before the pure-torch `F.linear`. Their parity tests stay green.
  The matmul itself is untouched (still `F.linear`) — the hard fused-matmul sub-phase has NOT started.

### Sub-task 0 — load-time guard for the `data_ptr()`-is-the-`MTLBuffer` contract

The blind `(__bridge id<MTLBuffer>)` cast rides on an **undocumented** torch internal. Hardened with a
cheap **one-time** check at native-library load (`MpsBNBNativeLibrary.verify_buffer_contract()` →
`extern "C" bnb_mps_check_buffer_contract`): it takes a real MPS tensor's `data_ptr()` + its byte size
and confirms the pointer resolves to a genuine `id<MTLBuffer>` (protocol conformance + `[length]` ≥
size), guarded by `@try/@catch`. If a future torch breaks the contract, `get_mps_library()` **disables
the native path and logs a clear, actionable error** (falls back to pure-torch — no crash, no silent
corruption); `BNB_MPS_REQUIRE_NATIVE=1` then turns that into a hard test failure. Verified: real tensor
→ 1, null pointer → 0, oversize length → 0 (`test_buffer_contract_guard`).

**Unchanged debt (not regressed):** the per-call offset-0 copy of inputs. `gemv_4bit`/`gemm_4bit`
fused matmul and the int8/optimizer ops remain out of scope. (The wheel-packaging gap is now closed
— see [02-packaging](02-packaging.md).)

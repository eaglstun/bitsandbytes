# Phase 1 audit (2026-07-08): the baseline before any native kernel

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Original status header

**Date:** 2026-07-08 (Phases 1–3) · 2026-07-14 (Phases M1–M4, 4-bit matmul) ·
2026-09-03 (Phase M5, bf16 gemm — [06-bf16-gemm](06-bf16-gemm.md)) ·
**Branch:** `feature/mps-metal-kernels` (base: `777c145`), then `feature/mps-matmul`,
then `feat/mps-gemm-4bit-bf16`
**Machine:** Apple Silicon (arm64), macOS **26.4.1** (M5: macOS **26.5**, M4 Max)
**Stack:** Python 3.14.2 · torch **2.12.1** · bitsandbytes 0.50.0.dev0
**Harness:** `tests/test_mps_parity.py` — Phase-1 baseline (no native build): **183 passed, 1 xfailed
(strict), 0 skipped**. Phase-3 source build (`-DCOMPUTE_BACKEND=mps`, `BNB_MPS_REQUIRE_NATIVE=1`):
**293 passed, 1 xfailed**, with `quantize_blockwise`, `dequantize_blockwise`, `dequantize_4bit`, and
`quantize_4bit` all running through hand-written Metal and bit-exact vs the CPU oracle. Post-M4
build (`-DCOMPUTE_BACKEND=mps`, `BNB_MPS_REQUIRE_NATIVE=1`): **329 passed, 0 xfailed** — the lion
weight-decay divergence that was a strict `xfail` is now fixed upstream and is a passing regression
test ([08-fixes](08-fixes.md)), and the 4-bit matmuls are native per [notes 04–07](04-gemv-gemm.md).

This was the Phase-1 deliverable ([PORT_PLAN.md §3 audit](../plans/PORT_PLAN.md)) plus the Phase-2 result (first native kernel end to end).
Re-verify against `bitsandbytes/_ops.py` and `bitsandbytes/backends/mps/ops.py` before trusting this
after a rebase. The Phase-2 native path is described in [01-quant-kernels](01-quant-kernels.md).

## What actually ran on the audit machine

- **Hub kernels: NEVER run here.** macOS 26.4.1 passes the version gate, but the
  `kernels` package is **not installed**, so `_get_kernel()` fails its import once and
  latches `_kernel_load_failed = True` for the process. Every "Hub-first" op silently
  uses its pure-torch fallback. To exercise the Hub path: `pip install kernels` and
  re-run the parity harness (the same tests then cover it, blocksize-gated).
- **bitsandbytes-native Metal kernels: do not exist yet** (see [the csrc audit below](00-phase1-audit.md)). Nothing in this
  audit exercises `csrc/mps_ops.mm` / `csrc/mps_kernels.metal`.
- **No silent CPU fallback.** `PYTORCH_ENABLE_MPS_FALLBACK` is unset, so any aten op
  missing on MPS would raise instead of quietly routing to CPU. All "parity green"
  results below therefore represent genuine execution on the MPS device (via aten MPS
  kernels) — but **zero** of them represent bitsandbytes-native Metal coverage. This is
  a fallback-quality baseline, which is exactly what Phases 2–3 replace.
- **CPU oracle = `default` backend.** On this source checkout the native library is the
  error-handler mock (`cextension.lib` is `ErrorHandlerMockBNBNativeLibrary`) and the
  host is aarch64 (no AVX512), so none of the lib-gated `cpu` registrations for the
  quant ops exist; the `cpu` device resolves to the same `default` pure-torch kernels.
  Exception: `optimizer_update_32bit` and `optimizer_update_8bit_blockwise` have
  unconditional `cpu` registrations (`backends/cpu/ops.py`), which is how the lion
  divergence in [08-fixes](08-fixes.md) was caught.
- **torch.compile:** the `_try_torch_compile` wrappers compile successfully; alternating
  cpu/mps calls trips dynamo's recompile limit (8) after which execution transparently
  falls back to eager. No correctness impact observed.

---

## Native (`csrc`) path at the time — confirmed doubly dead

Verified against [PORT_PLAN.md §1](../plans/PORT_PLAN.md) claims, at `777c145`:

- `csrc/mps_ops.mm` (62 lines): `quantize_mps` is `NSLog(@"Not implemented"); return nil;`.
  `get_library()` loads `bitsandbytes.metallib` by **CWD-relative path** (line 33) —
  will not survive an installed package; must be resolved relative to the dylib/package
  dir in Phase 2.
- `csrc/mps_kernels.metal` (117 lines): exactly one kernel (`quantize`, scalar binary
  search into a 256-entry code table). Its math predates the current op registry and is
  **unvalidated** — validate against the CPU code table before using it as the Phase-2
  starting point.
- `metallib` appears **nowhere** in `bitsandbytes/` Python: no loader, no packaging
  reference. `cextension.py` only handles CUDA/ROCm/XPU libraries; on this machine it
  yields the error-handler mock.
- CMake scaffolding (`-DCOMPUTE_BACKEND=mps` → `libbitsandbytes_mps.dylib` +
  `bitsandbytes/bitsandbytes.metallib`) exists but was **not** built or exercised in
  Phase 1 (per plan: Phase 1 audits the existing backend; no native build required).

## Parity baseline at the time

**Baseline record (2026-07-08, torch 2.12.1, macOS 26.4.1): 183 passed, 1 xfailed
(strict; the lion divergence), 0 skipped, ~7 s** (no native build).

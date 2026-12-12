# Phase M4: the per-call sync tax and the offset-0 input copy

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

## Phase M4 — the per-call sync tax: measured, decomposed, and why it stays

Every native op runs on a **private** `MTLCommandQueue` and pays: `torch.mps.synchronize()` before
dispatch (torch's pending writes to the inputs must be materialized) and `waitUntilCompleted` after
commit (outputs complete before torch reads them). `BNB_MPS_PROFILE=1` now decomposes each call
(`sched` = commit → GPU start, `gpu` = kernel execution, `done` = GPU end → wait return; timebase
`mach_absolute_time`, same clock as `GPUStartTime`). Steady-state, fp16, idle torch queue:

| call               | total wall | pre-sync | encode  | sched   | gpu     | done    | fixed tax (non-gpu) |
| ------------------ | ---------- | -------- | ------- | ------- | ------- | ------- | ------------------- |
| gemv 4096×4096     | 0.29ms     | ~1µs     | ~0.02ms | ~0.07ms | 0.137ms | ~0.07ms | **~0.15ms (~52%)**  |
| gemv 11008×4096    | 0.50ms     | ~1µs     | ~0.02ms | ~0.10ms | 0.339ms | ~0.06ms | ~0.16ms (~32%)      |
| gemm M=8 (4096²)   | 0.59ms     | ~1µs     | ~0.02ms | ~0.06ms | ~0.39ms | ~0.07ms | ~0.17ms (~30%)      |
| gemm M=512 (4096²) | 1.55ms     | ~2µs     | ~0.02ms | ~0.07ms | 1.30ms  | ~0.07ms | ~0.16ms (~10%)      |

Two distinct costs:

1. **The fixed ~0.15ms/call round trip** (encode + commit→GPU-start scheduling + completion
   delivery). This is inherent to one-command-buffer-per-call on a private queue, NOT to the
   `torch.mps.synchronize()` itself — which is ~1µs when torch's queue is idle.
2. **Lost overlap when torch's queue is busy:** the pre-sync blocks until torch's pending work
   drains (measured 1.3ms with a pending 4096² fp16 matmul). That work would run anyway; the cost
   is serialization — the CPU stalls instead of encoding ahead.

**Why the private queue + both syncs stay (the Task-1 investigation, torch 2.12.1):**

- **torch exposes no queue/stream handle.** Nothing in `torch.mps` / `torch._C._mps_*` returns the
  `MTLCommandQueue` or `MPSStream` (only events, shader compilation, and synchronize exist; there
  is no `torch.mps.current_stream()` in 2.12.1).
- **The C++ internals are reachable only as an ABI trap.** `libtorch_cpu.dylib` exports
  `at::mps::getCurrentMPSStream()` and some `MPSStream` methods, but: `commandQueue()`/`queue()`
  are inline (recovering them means reading ivars at header-derived offsets — layout-dependent);
  `commit()`/`flush()` are private; every encode must run on torch's private `_serialQueue`
  dispatch queue to avoid racing its kernel-coalescing encoder; and `SyncType` enum values would
  be assumed. dlsym-ing mangled C++ internals from a torch-independent ctypes dylib is exactly the
  miscast class of bug the load-time buffer-contract guard exists to prevent. Rejected.
- **Sharing only the queue would not remove the pre-sync anyway.** Command buffers execute in
  COMMIT order, and torch batches encodes into an uncommitted `MPSCommandBuffer` — a buffer we
  commit first can run before torch's earlier-issued-but-uncommitted writes. Correct ordering
  still requires torch to flush, which is also not exposed.
- **Future directions (recorded, not taken):** (a) build the mps backend as a libtorch-linked
  torch extension using `getCurrentMPSStream()` — the sanctioned C++ route, but it couples the
  binary to the torch ABI/version, contrary to bnb's ship-one-binary packaging; (b)
  `torch.mps.compile_shader` (documented since ~torch 2.7) dispatches user MSL on torch's own
  stream and would eliminate both syncs for the pure-MSL kernels — but it is runtime source
  compilation (the `-fno-fast-math` metallib guarantees would need re-validation) and cannot host
  the `MPSMatrixMultiplication` gemm. Either is a re-architecture, out of M4 scope.

**Guard:** `test_sync_discipline_interleave_stress` interleaves dependent torch writes with native
matmuls on the same buffers, parity-checked every iteration. Verified to have teeth: with
`torch.mps.synchronize` no-op'd it fails **30/30** iterations; with the discipline intact it passes
100%. Any future change to the sync must keep this test green.

## Phase M4 — offset-0 input copy: pointer semantics verified, clone stays

`_ensure_native_buffer` `.clone()`s any input with `storage_offset != 0`. [§5](../plans/NEXT_MATMUL_PLAN.md) of
`NEXT_MATMUL_PLAN.md` asked whether that copy can be replaced by binding at a byte offset.
Verified on this build (torch 2.12.1):

- **A view's `data_ptr()` is `base_ptr + storage_offset * itemsize`** — raw pointer arithmetic
  (probed: a fp32 view at offset 128 reads exactly +512 bytes). It is NOT an `id<MTLBuffer>`;
  even objc-probing such an interior pointer (protocol conformance inside `@try/@catch`)
  **SIGSEGVs the process** — the crash is not catchable. The clone is load-bearing; casting a
  view's `data_ptr()` would be silent-corruption-or-crash.
- **New finding (better than the plan's §5 feared):** the base buffer object IS recoverable from Python —
  `t.untyped_storage().data_ptr()` returns the base allocation pointer, which passes the
  buffer-contract check as a genuine `id<MTLBuffer>` of the full allocation size. So safe offset
  binding is _possible_: bind `untyped_storage().data_ptr()` with
  `[enc setBuffer:base offset:storage_offset*itemsize atIndex:i]` (plus alignment guards for the
  kernels' vectorized uint4 loads).
- **Decision: not implemented.** Steady-state matmul inputs (activations, quant state) are fresh
  offset-0 allocations — the clone almost never fires in the QLoRA path — and the change would
  touch every C ABI entry point for no measured benefit. The recipe above is recorded for when a
  workload actually hits the copy. `test_view_data_ptr_is_base_plus_offset` pins the verified
  semantics so a future torch that changes them fails loudly instead of silently invalidating
  `_ensure_native_buffer`'s premise.

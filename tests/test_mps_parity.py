"""CPU-as-oracle parity tests for the MPS backend (Phase 1 of the Apple Silicon Metal port).

For every op the ``mps`` backend currently supports, these tests run the same seeded
inputs through the CPU path (on a source checkout without a native build, the ``cpu``
device resolves to the ``default`` pure-PyTorch backend -- the oracle) and through the
``mps`` path, then assert agreement within documented per-dtype tolerances.

Tolerances (empirically calibrated on torch 2.12.1 / macOS 26.4.1, see
``docs/apple_silicon/MPS_STATUS.md`` for the measured baseline):

- Quantization artifacts (uint8 codes, packed nibbles) must be **bit-exact**: both
  paths share the same fp32 quantization math, and any mismatch means a wrong bucket,
  not a rounding difference.
- ``absmax`` and other fp32 statistics: tight fp32 tolerance.
- Matmul outputs (gemv_4bit / gemm_4bit / int8 matmuls): fp32 tight; fp16/bf16 looser,
  following the per-dtype convention used for CUDA (fp32 1e-5, fp16 1e-2, bf16 4e-2
  absolute), so the same bounds keep working once native Metal kernels replace the
  pure-torch fallbacks in Phase 2+.

The whole module skips when MPS is not available.
"""

import os

import pytest
import torch

import bitsandbytes
import bitsandbytes.functional as F
from tests.helpers import describe_dtype, id_formatter

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")

# Whether the hand-written Metal quantize_blockwise kernel is built and loaded on this
# machine. Set BNB_MPS_REQUIRE_NATIVE=1 to make the build-verification tests fail loudly
# (rather than skip) when the native library did not load -- used to gate a source build.
try:
    import bitsandbytes.backends.mps.ops as _mps_ops

    _NATIVE_AVAILABLE = _mps_ops._native_available()
except Exception:
    _mps_ops = None
    _NATIVE_AVAILABLE = False

_REQUIRE_NATIVE = os.environ.get("BNB_MPS_REQUIRE_NATIVE") == "1"

FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BLOCKSIZES = [64, 128, 256, 512]

# Per-dtype (rtol, atol) for comparing MPS results against the CPU oracle.
# fp32 divergence comes only from accumulation order (measured <= ~8e-6 at K<=256);
# fp16/bf16 get the looser bounds to absorb half-precision rounding.
PARITY_TOLERANCE = {
    torch.float32: (1e-6, 1e-5),
    torch.float16: (1e-3, 1e-2),
    torch.bfloat16: (1e-2, 4e-2),
}


def assert_parity(res_mps: torch.Tensor, res_cpu: torch.Tensor, dtype: torch.dtype):
    """Assert an MPS result matches the CPU oracle within the documented tolerance."""
    assert res_mps.device.type == "mps"
    rtol, atol = PARITY_TOLERANCE[dtype]
    torch.testing.assert_close(res_mps.cpu(), res_cpu, rtol=rtol, atol=atol)


def assert_bit_exact(res_mps: torch.Tensor, res_cpu: torch.Tensor):
    """Quantized codes must match bucket-for-bucket, not just approximately."""
    assert res_mps.device.type == "mps"
    if res_cpu.dtype != torch.uint8:
        res_cpu = res_cpu.view(torch.uint8)
        res_mps = res_mps.view(torch.uint8)
    mismatched = (res_mps.cpu() != res_cpu).sum().item()
    assert mismatched == 0, f"{mismatched}/{res_cpu.numel()} quantized values differ from CPU oracle"


class TestBlockwise8bitParity:
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_quantize_blockwise(self, dtype, blocksize):
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_blockwise(A.to("mps"), code.to("mps"), blocksize)

        assert q_mps.shape == q_cpu.shape
        assert q_mps.dtype == torch.uint8
        assert_bit_exact(q_mps, q_cpu)
        assert_parity(absmax_mps, absmax_cpu, torch.float32)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_dequantize_blockwise(self, dtype, blocksize):
        # As of Phase 3 there IS an mps registration for dequantize_blockwise: native Metal
        # when built, else the same pure-torch compute the default backend uses.
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)

        # Quantize once on CPU so both dequant paths see identical inputs.
        q, absmax = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)

        dq_cpu = torch.ops.bitsandbytes.dequantize_blockwise(q, absmax, code, blocksize, dtype)
        dq_mps = torch.ops.bitsandbytes.dequantize_blockwise(
            q.to("mps"), absmax.to("mps"), code.to("mps"), blocksize, dtype
        )

        assert dq_mps.shape == A.shape
        assert dq_mps.dtype == dtype
        assert_parity(dq_mps, dq_cpu, dtype)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_roundtrip_reconstruction(self, dtype, blocksize):
        """quantize->dequantize entirely on MPS reconstructs as well as the CPU oracle."""
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)
        dq_cpu = torch.ops.bitsandbytes.dequantize_blockwise(q_cpu, absmax_cpu, code, blocksize, dtype)

        A_mps = A.to("mps")
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_blockwise(A_mps, code.to("mps"), blocksize)
        dq_mps = torch.ops.bitsandbytes.dequantize_blockwise(q_mps, absmax_mps, code.to("mps"), blocksize, dtype)

        err_cpu = (dq_cpu.float() - A.float()).abs().mean().item()
        err_mps = (dq_mps.cpu().float() - A.float()).abs().mean().item()

        # Dynamic 8-bit reconstruction of randn is ~1e-2 mean abs error; "confident
        # garbage" would be ~1.0. The MPS error must also track the oracle closely.
        assert err_mps < 0.05, f"MPS roundtrip error {err_mps} implausibly high"
        assert err_mps == pytest.approx(err_cpu, rel=0.02)


def _require_native():
    """Skip (or hard-fail under BNB_MPS_REQUIRE_NATIVE=1) when the native lib is absent."""
    if not _NATIVE_AVAILABLE:
        if _REQUIRE_NATIVE:
            pytest.fail(
                "BNB_MPS_REQUIRE_NATIVE=1 but the native MPS library did not load. "
                "Build it: cmake -DCOMPUTE_BACKEND=mps -S . -B . && cmake --build . --config Release"
            )
        pytest.skip("Native MPS library not built (using Hub/pure-torch fallback).")


class TestNativeMetalPath:
    """Native-Metal verification: quant/dequant ops through the hand-written kernels.

    These assert the native path is exercised (not a fallback) and stays bit-exact vs the
    CPU oracle. When the native library is not built, they skip -- unless
    BNB_MPS_REQUIRE_NATIVE=1, which turns the missing library into a hard failure so a
    source-build verification run cannot silently pass on the fallback.
    """

    @pytest.fixture(autouse=True)
    def _force_native_routing(self, monkeypatch):
        """Keep these tests on the native kernels wherever the routing would pick another path.

        With the Hub kernel installed, quantize_4bit (NF4) and dequantize_4bit route to it first,
        and small dequantize_blockwise calls route to pure torch (see TestRouting). Without this
        fixture the native kernels would silently go untested on any machine with `kernels`.
        """
        if _mps_ops is not None:
            monkeypatch.setattr(_mps_ops, "_get_kernel", lambda: None)
            monkeypatch.setattr(_mps_ops, "_DEQUANTIZE_BLOCKWISE_TORCH_MAX_NUMEL", -1)

    def test_native_library_loaded(self):
        _require_native()
        from bitsandbytes.cextension import get_mps_library

        assert get_mps_library() is not None

    def test_buffer_contract_guard(self):
        """The data_ptr()-is-the-MTLBuffer guard: passes for a real MPS tensor, rejects
        a bogus pointer and an oversized length. A future torch that breaks the contract
        must be caught here rather than corrupting a Metal dispatch."""
        _require_native()
        import ctypes as ct

        from bitsandbytes.cextension import get_mps_library

        lib = get_mps_library()
        # Re-running the load-time verification must not raise on this torch.
        lib.verify_buffer_contract()

        t = torch.empty(64, dtype=torch.float32, device="mps")
        torch.mps.synchronize()
        check = lib._lib.bnb_mps_check_buffer_contract
        assert check(ct.c_void_p(t.data_ptr()), ct.c_int64(t.numel() * 4)) == 1
        assert check(ct.c_void_p(0), ct.c_int64(0)) == 0  # null pointer rejected
        assert check(ct.c_void_p(t.data_ptr()), ct.c_int64(10**9)) == 0  # oversize rejected

    def test_view_data_ptr_is_base_plus_offset(self):
        """Pins the pointer semantics that force the offset-0 clone in _ensure_native_buffer
        (verified in Phase M4): for an MPS view with storage_offset != 0, data_ptr() is
        base_ptr + storage_offset * itemsize -- raw pointer arithmetic, NOT an id<MTLBuffer>
        (casting it would be a miscast; even objc-probing such an interior pointer
        SIGSEGVs). The base buffer object IS recoverable via untyped_storage().data_ptr(),
        which is the documented recipe should offset binding ever be implemented. If this
        test fails, torch changed the contract -- re-verify _ensure_native_buffer before
        trusting the native ops."""
        _require_native()
        import ctypes as ct

        from bitsandbytes.cextension import get_mps_library

        lib = get_mps_library()
        check = lib._lib.bnb_mps_check_buffer_contract

        base = torch.arange(1024, dtype=torch.float32, device="mps")
        view = base[128:]
        torch.mps.synchronize()

        # A view's data_ptr() is base + offset bytes (raw arithmetic, not an objc object)...
        assert view.storage_offset() == 128
        assert view.data_ptr() - base.data_ptr() == 128 * base.element_size()
        # ...while the storage's data_ptr() is the base allocation, which IS the MTLBuffer.
        storage = view.untyped_storage()
        assert storage.data_ptr() == base.data_ptr()
        assert check(ct.c_void_p(storage.data_ptr()), ct.c_int64(storage.nbytes())) == 1
        # Deliberately NOT calling check() on view.data_ptr(): an interior pointer is not
        # an objc object, and probing it segfaults (uncatchable by @try/@catch) -- which is
        # exactly why _ensure_native_buffer must keep cloning offset != 0 views.

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_quantize_blockwise_native_bit_exact(self, dtype, blocksize):
        if not _NATIVE_AVAILABLE:
            if _REQUIRE_NATIVE:
                pytest.fail("BNB_MPS_REQUIRE_NATIVE=1 but native path unavailable.")
            pytest.skip("Native MPS library not built.")

        torch.manual_seed(1337)
        A = torch.randn(1024, 1024, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)
        # This dispatches through the native Metal kernel (routing is automatic on mps).
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_blockwise(A.to("mps"), code.to("mps"), blocksize)

        # The kernel mirrors the reference math exactly (fp32 reductions, correctly-rounded
        # division via -fno-fast-math), so codes AND absmax must be bit-exact.
        assert_bit_exact(q_mps, q_cpu)
        assert torch.equal(absmax_mps.cpu(), absmax_cpu)

    @pytest.mark.parametrize("blocksize", [64, 256])
    def test_native_partial_block_bit_exact(self, blocksize):
        """Tail block (numel not divisible by blocksize) is also bit-exact."""
        if not _NATIVE_AVAILABLE:
            if _REQUIRE_NATIVE:
                pytest.fail("BNB_MPS_REQUIRE_NATIVE=1 but native path unavailable.")
            pytest.skip("Native MPS library not built.")

        torch.manual_seed(1337)
        A = torch.randn(7, blocksize - 1, dtype=torch.float32)
        code = F.create_dynamic_map().to(torch.float32)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_blockwise(A.to("mps"), code.to("mps"), blocksize)

        assert_bit_exact(q_mps, q_cpu)
        assert torch.equal(absmax_mps.cpu(), absmax_cpu)

    # ---- Phase 3: dequantize_blockwise (newly registered on mps), + the 4-bit ops ----

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_dequantize_blockwise_native(self, dtype, blocksize):
        _require_native()
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)
        q, absmax = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)

        dq_cpu = torch.ops.bitsandbytes.dequantize_blockwise(q, absmax, code, blocksize, dtype)
        dq_mps = torch.ops.bitsandbytes.dequantize_blockwise(
            q.to("mps"), absmax.to("mps"), code.to("mps"), blocksize, dtype
        )
        # fp32 kernel + a torch .to(dtype) cast reproduces the reference exactly.
        assert dq_mps.dtype == dtype
        assert torch.equal(dq_mps.cpu(), dq_cpu)

    # ---- dequantize_blockwise.out (formerly a known gap: NotImplementedError on mps) ----

    @staticmethod
    def _blockwise_inputs(dtype, blocksize, shape=(256, 256)):
        torch.manual_seed(1337)
        A = torch.randn(*shape, dtype=dtype)
        code = F.create_dynamic_map().to(torch.float32)
        q, absmax = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)
        dq_cpu = torch.ops.bitsandbytes.dequantize_blockwise(q, absmax, code, blocksize, dtype)
        return q.to("mps"), absmax.to("mps"), code.to("mps"), dq_cpu

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_dequantize_blockwise_out_native(self, dtype, blocksize):
        _require_native()
        q, absmax, code, dq_cpu = self._blockwise_inputs(dtype, blocksize)
        out = torch.full(q.shape, float("nan"), dtype=dtype, device="mps")  # unwritten -> NaN -> fails
        ptr = out.data_ptr()

        ret = torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, blocksize, dtype, out=out)

        assert ret is None
        assert out.data_ptr() == ptr  # filled in place, not rebound
        assert torch.equal(out.cpu(), dq_cpu)

    def test_dequantize_blockwise_out_via_functional(self):
        """The user-facing path: F.dequantize_blockwise(..., out=) returns the caller's buffer."""
        _require_native()
        torch.manual_seed(1337)
        A = torch.randn(1000, 33, device="mps")  # numel not a multiple of the blocksize
        q, state = F.quantize_blockwise(A, blocksize=256)
        out = torch.empty_like(A)

        ret = F.dequantize_blockwise(q, state, out=out)

        assert ret is out
        assert torch.equal(out, F.dequantize_blockwise(q, state))

    @pytest.mark.parametrize("layout", ["offset_view", "transposed"], ids=["out=offset-view", "out=non-contiguous"])
    def test_dequantize_blockwise_out_into_views(self, layout):
        """`out` that is not a fresh offset-0 contiguous buffer must still be filled correctly.

        A view's data_ptr() is base+offset, not an MTLBuffer (notes/05-sync-and-offsets.md): handing it to
        the kernel directly would corrupt memory or crash, so these must go through a temporary.
        The surrounding sentinel region must come out untouched.
        """
        _require_native()
        q, absmax, code, dq_cpu = self._blockwise_inputs(torch.float32, 256, shape=(64, 64))
        if layout == "offset_view":
            backing = torch.full((2, 64, 64), -7.0, device="mps")
            out = backing[1]  # storage_offset != 0
            assert out.storage_offset() != 0
        else:
            backing = torch.full((64, 64), -7.0, device="mps")
            out = backing.t()
            assert not out.is_contiguous()

        torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, 256, torch.float32, out=out)

        assert torch.equal(out.cpu(), dq_cpu)
        if layout == "offset_view":
            assert torch.all(backing[0] == -7.0)  # the neighbouring region was not written

    @pytest.mark.parametrize("case", ["fp32_fresh", "fp16", "offset_view", "transposed"], ids=lambda c: f"out={c}")
    def test_dequantize_blockwise_out_pointer_routing(self, monkeypatch, case):
        """Only a fresh fp32 contiguous offset-0 `out` may be handed to the kernel directly.

        The value tests above cannot tell a direct write from temporary+copy_ (both fill `out`
        in place), so spy on the native call: the fresh-fp32 case must get out's own pointer
        (no temporary), and every other layout must get a different, temporary buffer -- a
        view's data_ptr() reaching the kernel would be corruption or a process crash (notes/05-sync-and-offsets.md).
        """
        _require_native()
        dtype = torch.float16 if case == "fp16" else torch.float32
        q, absmax, code, dq_cpu = self._blockwise_inputs(dtype, 256, shape=(64, 64))
        if case == "offset_view":
            out = torch.empty(2, 64, 64, device="mps")[1]
        elif case == "transposed":
            out = torch.empty(64, 64, device="mps").t()
        else:
            out = torch.empty(64, 64, dtype=dtype, device="mps")

        seen = []
        native = _mps_ops._mps_native
        real = native.bnb_mps_dequantize_blockwise
        monkeypatch.setattr(native, "bnb_mps_dequantize_blockwise", lambda *a: (seen.append(a[3]), real(*a))[1])

        torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, 256, dtype, out=out)

        assert len(seen) == 1
        if case == "fp32_fresh":
            assert seen[0] == out.data_ptr()
        else:
            assert seen[0] != out.data_ptr()
        assert torch.equal(out.cpu(), dq_cpu)

    def test_dequantize_blockwise_out_without_native(self, monkeypatch):
        """With the native handle forced off, the .out overload still works (pure-torch)."""
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")
        q, absmax, code, dq_cpu = self._blockwise_inputs(torch.float32, 128, shape=(64, 64))
        monkeypatch.setattr(_mps_ops, "_mps_native", None, raising=False)
        assert _mps_ops._native_available() is False

        out = torch.empty(64, 64, device="mps")
        torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, 128, torch.float32, out=out)
        assert_parity(out, dq_cpu, torch.float32)

    def test_dequantize_blockwise_out_validates(self):
        """Same contract and messages as the CUDA kernel."""
        _require_native()
        q, absmax, code, _ = self._blockwise_inputs(torch.float32, 256, shape=(64, 64))
        with pytest.raises(ValueError, match=r"out\.dtype"):
            out = torch.empty(64, 64, dtype=torch.float16, device="mps")
            torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, 256, torch.float32, out=out)
        with pytest.raises(ValueError, match=r"out\.shape"):
            out = torch.empty(64 * 64, device="mps")
            torch.ops.bitsandbytes.dequantize_blockwise.out(q, absmax, code, 256, torch.float32, out=out)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage"))
    def test_quantize_4bit_native(self, dtype, quant_type, blocksize, storage_dtype):
        _require_native()
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, storage_dtype)
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), blocksize, quant_type, storage_dtype)

        assert q_mps.dtype == storage_dtype
        assert q_mps.shape == q_cpu.shape
        # Packed nibbles bit-exact (view-as-uint8 avoids NaN!=NaN on the bf16 reinterpret).
        assert_bit_exact(q_mps, q_cpu)
        assert torch.equal(absmax_mps.cpu(), absmax_cpu)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_dequantize_4bit_native(self, dtype, quant_type, blocksize):
        _require_native()
        torch.manual_seed(1337)
        shape = (256, 256)
        A = torch.randn(shape, dtype=dtype)
        q, absmax = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)

        dq_cpu = torch.ops.bitsandbytes.dequantize_4bit(q, absmax, blocksize, quant_type, shape, dtype)
        dq_mps = torch.ops.bitsandbytes.dequantize_4bit(
            q.to("mps"), absmax.to("mps"), blocksize, quant_type, shape, dtype
        )
        assert dq_mps.shape == shape
        assert dq_mps.dtype == dtype
        assert torch.equal(dq_mps.cpu(), dq_cpu)

    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_4bit_native_partial_block_bit_exact(self, quant_type, blocksize):
        """Odd-numel tail (the padding nibble) is bit-exact for quantize AND dequantize."""
        _require_native()
        torch.manual_seed(1337)
        shape = (7, blocksize - 1)  # numel not divisible by blocksize; odd for odd blocksize-1
        A = torch.randn(shape, dtype=torch.float32)

        q_cpu, am_cpu = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)
        q_mps, am_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), blocksize, quant_type, torch.uint8)
        assert_bit_exact(q_mps, q_cpu)
        assert torch.equal(am_mps.cpu(), am_cpu)

        dq_cpu = torch.ops.bitsandbytes.dequantize_4bit(q_cpu, am_cpu, blocksize, quant_type, shape, torch.float32)
        dq_mps = torch.ops.bitsandbytes.dequantize_4bit(q_mps, am_mps, blocksize, quant_type, shape, torch.float32)
        assert torch.equal(dq_mps.cpu(), dq_cpu)

    # ---- Phase M2: fused gemv_4bit (dequant + dot product in one Metal kernel) ----

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [64, 256])
    def test_gemv_4bit_native_fused(self, dtype, quant_type, blocksize, monkeypatch):
        """gemv_4bit routes through the fused native Metal kernel (asserted via a spy, not
        assumed) and matches the CPU oracle within the documented per-dtype tolerances."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        calls = []
        orig = _mps_ops._gemv_4bit_native

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(_mps_ops, "_gemv_4bit_native", spy)

        torch.manual_seed(1337)
        # K=256 matches the size the fp32 tolerance was calibrated at (accumulation-order
        # deviation vs the CPU oracle grows with K; at K=512 a single fp32 element lands at
        # ~1.2e-5, just past the 1e-5 atol -- order noise, not a dequant bug).
        out_features, in_features = 1024, 256
        A = torch.randn(1, 1, in_features, dtype=dtype)
        B = torch.randn(out_features, in_features, dtype=dtype)
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, blocksize, quant_type, torch.uint8)
        code = F.get_4bit_type(quant_type, device="cpu", blocksize=blocksize)

        out_cpu = torch.ops.bitsandbytes.gemv_4bit(A, B_q, B.shape, absmax, code, blocksize)
        out_mps = torch.ops.bitsandbytes.gemv_4bit(
            A.to("mps"), B_q.to("mps"), B.shape, absmax.to("mps"), code.to("mps"), blocksize
        )

        assert calls, "gemv_4bit did not route through the fused native Metal kernel"
        assert out_mps.shape == (1, 1, out_features)
        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)

    def test_gemv_4bit_unaligned_k_uses_fallback(self, monkeypatch):
        """K % 32 != 0 cannot take the fused kernel (uint4 row loads); it must fall back to
        dequant + F.linear and still be correct."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        def fail_if_called(*args, **kwargs):
            pytest.fail("fused native gemv_4bit must not be used when K % 32 != 0")

        monkeypatch.setattr(_mps_ops, "_gemv_4bit_native", fail_if_called)

        torch.manual_seed(1337)
        out_features, in_features = 128, 80  # K % 32 == 16
        A = torch.randn(1, 1, in_features, dtype=torch.float32)
        B = torch.randn(out_features, in_features, dtype=torch.float32)
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, 64, "nf4", torch.uint8)
        code = F.get_4bit_type("nf4", device="cpu", blocksize=64)

        out_cpu = torch.ops.bitsandbytes.gemv_4bit(A, B_q, B.shape, absmax, code, 64)
        out_mps = torch.ops.bitsandbytes.gemv_4bit(
            A.to("mps"), B_q.to("mps"), B.shape, absmax.to("mps"), code.to("mps"), 64
        )
        assert_parity(out_mps, out_cpu, torch.float32)

    # ---- Phase M3: native gemm_4bit (dequant scratch + MPSMatrixMultiplication + bias) ----

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("has_bias", [False, True], ids=id_formatter("has_bias"))
    @pytest.mark.parametrize("compress_statistics", [False, True], ids=id_formatter("compress_statistics"))
    def test_gemm_4bit_native(self, dtype, quant_type, has_bias, compress_statistics, monkeypatch):
        """gemm_4bit routes through the native one-command-buffer Metal path (asserted via a
        spy) and matches the CPU oracle within the documented per-dtype tolerances. All three
        dtypes are native: fp32/fp16 via MPSMatrixMultiplication, bf16 via MPSGraph (which has
        a bf16 matmul where MPSMatrixMultiplication hard-asserts on anything but
        fp32/fp16/int8/int16)."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        calls = []
        orig = _mps_ops._gemm_4bit_native

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(_mps_ops, "_gemm_4bit_native", spy)

        torch.manual_seed(1337)
        # K=256 matches the size the fp32 tolerance was calibrated at (MPSMatrixMultiplication's
        # accumulation order differs from F.linear's; deviation grows with K).
        N, K, blocksize = 128, 256, 64
        A = torch.randn(2, 2, K, dtype=dtype)
        B = torch.randn(N, K, dtype=dtype)
        bias = torch.randn(N, dtype=dtype) if has_bias else None

        B_q, qs = bitsandbytes.functional.quantize_4bit(
            B, blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )
        B_q_mps, qs_mps = bitsandbytes.functional.quantize_4bit(
            B.to("mps"), blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )

        if compress_statistics:
            out_cpu = torch.ops.bitsandbytes.gemm_4bit(
                A,
                B_q,
                list(B.shape),
                qs.state2.absmax,
                blocksize,
                quant_type,
                bias=bias,
                absmax_8bit=qs.absmax,
                absmax_code=qs.state2.code,
                absmax_offset=qs.offset,
            )
            out_mps = torch.ops.bitsandbytes.gemm_4bit(
                A.to("mps"),
                B_q_mps,
                list(B.shape),
                qs_mps.state2.absmax,
                blocksize,
                quant_type,
                bias=bias.to("mps") if bias is not None else None,
                absmax_8bit=qs_mps.absmax,
                absmax_code=qs_mps.state2.code,
                absmax_offset=qs_mps.offset,
            )
        else:
            out_cpu = torch.ops.bitsandbytes.gemm_4bit(
                A, B_q, list(B.shape), qs.absmax, blocksize, quant_type, bias=bias
            )
            out_mps = torch.ops.bitsandbytes.gemm_4bit(
                A.to("mps"),
                B_q_mps,
                list(B.shape),
                qs_mps.absmax,
                blocksize,
                quant_type,
                bias=bias.to("mps") if bias is not None else None,
            )

        assert calls, "gemm_4bit did not route through the native Metal path"
        assert out_mps.shape == (2, 2, N)
        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)

    def test_gemm_4bit_bf16_is_native_and_matches_the_fallback(self, monkeypatch):
        """bf16 takes the native MPSGraph gemm and reproduces the dequant + F.linear fallback
        it replaced.

        That fallback is the sharper oracle here, not the CPU one: it is the exact composition
        bf16 ran before this path existed, on the same device, so any drift is a real change in
        what a QLoRA forward computes. Without bias the two agree BIT-EXACTLY, which is the
        assertion with teeth.

        With bias they can differ. The epilogue kernel computes (bf16)(gemm + bias) on an
        already-rounded gemm result where F.linear rounds once, so the error is one ulp of the
        *pre-add* magnitude -- which, wherever bias largely cancels the gemm result, is several
        ulp of the much smaller output. Relative-to-output tolerances are the wrong shape for
        that, so the biased case is held to the documented CPU parity tolerance instead.
        """
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")
        if not hasattr(_mps_ops._mps_native._lib, "bnb_mps_gemm_4bit_supports_bf16"):
            pytest.skip("dylib predates bf16 gemm support")

        calls = []
        orig = _mps_ops._gemm_4bit_native

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(_mps_ops, "_gemm_4bit_native", spy)

        torch.manual_seed(1337)
        N, K, blocksize = 128, 256, 64
        A = torch.randn(2, 2, K, dtype=torch.bfloat16)
        B = torch.randn(N, K, dtype=torch.bfloat16)
        bias = torch.randn(N, dtype=torch.bfloat16)
        B_q, qs = bitsandbytes.functional.quantize_4bit(B, blocksize=blocksize, quant_type="nf4")
        B_q_mps, qs_mps = bitsandbytes.functional.quantize_4bit(B.to("mps"), blocksize=blocksize, quant_type="nf4")

        B_dq = torch.ops.bitsandbytes.dequantize_4bit(
            B_q_mps.view(-1, 1), qs_mps.absmax, blocksize, "nf4", [N, K], torch.bfloat16
        )

        for use_bias in (False, True):
            b_cpu = bias if use_bias else None
            b_mps = bias.to("mps") if use_bias else None
            n_before = len(calls)

            out_cpu = torch.ops.bitsandbytes.gemm_4bit(
                A, B_q, list(B.shape), qs.absmax, blocksize, "nf4", bias=b_cpu
            )
            out_mps = torch.ops.bitsandbytes.gemm_4bit(
                A.to("mps"), B_q_mps, list(B.shape), qs_mps.absmax, blocksize, "nf4", bias=b_mps
            )
            assert len(calls) > n_before, f"bf16 gemm_4bit (bias={use_bias}) did not route native"
            assert out_mps.dtype == torch.bfloat16
            assert_parity(out_mps, out_cpu, torch.bfloat16)

            out_fallback = torch.nn.functional.linear(A.to("mps"), B_dq, b_mps)
            if not use_bias:
                assert torch.equal(out_mps, out_fallback), (
                    "bf16 native gemm must reproduce the dequant + F.linear fallback bit-exactly "
                    f"without bias; max deviation {(out_mps.float() - out_fallback.float()).abs().max().item()}"
                )

    # ---- Phase M6: fused gemm_4bit_backward (grad_A) ----

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("compress_statistics", [False, True], ids=id_formatter("compress_statistics"))
    def test_gemm_4bit_backward_native(self, dtype, quant_type, compress_statistics, monkeypatch):
        """grad_A = grad_output @ B_dq routes through the fused native path and matches both
        oracles.

        Two oracles, and the on-device one is the strict half: with no bias in the backward
        there is no epilogue to double-round, so the fused kernel must reproduce the dequant +
        torch.matmul composition it replaced BIT-EXACTLY. Any drift at all is a real change to
        the gradients a QLoRA run computes.
        """
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")
        if not hasattr(_mps_ops._mps_native._lib, "bnb_mps_gemm_4bit_bwd"):
            pytest.skip("dylib predates the fused backward")

        calls = []
        orig = _mps_ops._gemm_4bit_backward_native

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(_mps_ops, "_gemm_4bit_backward_native", spy)

        torch.manual_seed(1337)
        N, K, blocksize = 128, 256, 64
        grad_output = torch.randn(2, 2, N, dtype=dtype)
        B = torch.randn(N, K, dtype=dtype)

        # Quantize ONCE on cpu and move the state across, rather than quantizing independently on
        # each device. The subject of this test is the matmul, and independent quantization drags
        # in a confound that has nothing to do with it: with compress_statistics the absmax is
        # itself run through `quantize_blockwise`, whose CPU kernel snaps to a 65536-point LUT and
        # so disagrees with the exact MPS kernel on the occasional code (see the known
        # quantize_blockwise failures). One differing code in 512 shifts that block's scale by
        # ~9e-4, which lands in B_dq and blows the fp32 1e-5 tolerance -- a real discrepancy, but
        # an upstream one. Sharing the state makes both sides bit-identical by construction.
        B_q, qs = bitsandbytes.functional.quantize_4bit(
            B, blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )
        B_q_mps = B_q.to("mps")

        if compress_statistics:
            extra_cpu = dict(absmax_8bit=qs.absmax, absmax_code=qs.state2.code, absmax_offset=qs.offset)
            am_cpu = qs.state2.absmax
        else:
            extra_cpu = {}
            am_cpu = qs.absmax
        am_mps = am_cpu.to("mps")
        extra_mps = {k: v.to("mps") for k, v in extra_cpu.items()}

        out_cpu = torch.ops.bitsandbytes.gemm_4bit_backward(
            grad_output, B_q, list(B.shape), am_cpu, blocksize, quant_type, **extra_cpu
        )
        out_mps = torch.ops.bitsandbytes.gemm_4bit_backward(
            grad_output.to("mps"), B_q_mps, list(B.shape), am_mps, blocksize, quant_type, **extra_mps
        )

        assert calls, "gemm_4bit_backward did not route through the native Metal path"
        assert out_mps.shape == (2, 2, K)
        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)

        # ...and bit-exactly against the composition MatMul4Bit.backward used to run inline.
        absmax_mps = am_mps
        if compress_statistics:
            absmax_mps = (
                torch.ops.bitsandbytes.dequantize_blockwise.default(
                    extra_mps["absmax_8bit"], am_mps, extra_mps["absmax_code"], 256, torch.float32
                )
                + extra_mps["absmax_offset"]
            )
        B_dq = torch.ops.bitsandbytes.dequantize_4bit(
            B_q_mps.view(-1, 1), absmax_mps, blocksize, quant_type, [N, K], dtype
        )
        out_fallback = torch.matmul(grad_output.to("mps"), B_dq)
        assert torch.equal(out_mps, out_fallback), (
            "fused backward must reproduce dequant + torch.matmul bit-exactly (no bias epilogue "
            f"exists here to explain a difference); max deviation "
            f"{(out_mps.float() - out_fallback.float()).abs().max().item()}"
        )

    def test_gemm_4bit_backward_unaligned_k_uses_fallback(self, monkeypatch):
        """K % 32 != 0 cannot take the fused backward (uint4 loads in the chunked dequant)."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        def fail_if_called(*args, **kwargs):
            pytest.fail("native gemm_4bit_backward must not be used when K % 32 != 0")

        monkeypatch.setattr(_mps_ops, "_gemm_4bit_backward_native", fail_if_called)

        torch.manual_seed(1337)
        N, K, blocksize = 128, 80, 64  # K % 32 == 16
        grad_output = torch.randn(2, 2, N, dtype=torch.float32)
        B = torch.randn(N, K, dtype=torch.float32)
        B_q, qs = bitsandbytes.functional.quantize_4bit(B, blocksize=blocksize, quant_type="nf4")
        B_q_mps, qs_mps = bitsandbytes.functional.quantize_4bit(B.to("mps"), blocksize=blocksize, quant_type="nf4")

        out_cpu = torch.ops.bitsandbytes.gemm_4bit_backward(grad_output, B_q, list(B.shape), qs.absmax, blocksize, "nf4")
        out_mps = torch.ops.bitsandbytes.gemm_4bit_backward(
            grad_output.to("mps"), B_q_mps, list(B.shape), qs_mps.absmax, blocksize, "nf4"
        )
        assert_parity(out_mps, out_cpu, torch.float32)

    def test_linear4bit_bf16_autograd_is_unchanged_by_the_native_paths(self, monkeypatch):
        """End to end: toggling the native bf16 paths must not change what a Linear4bit computes.

        Without bias the whole fwd+bwd is bit-identical between the two arms. With bias only the
        FORWARD differs, by the one-ulp bias-epilogue double rounding documented in notes/06-bf16-gemm.md, and
        the gradient merely inherits it -- pinning that the fused backward adds no deviation of
        its own.
        """
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")
        if not hasattr(_mps_ops._mps_native._lib, "bnb_mps_gemm_4bit_bwd"):
            pytest.skip("dylib predates the fused backward")

        def run(disabled, use_bias):
            monkeypatch.setenv("BNB_MPS_DISABLE_BF16_GEMM", disabled)
            torch.manual_seed(0)
            lin = bitsandbytes.nn.Linear4bit(
                256, 256, bias=use_bias, compute_dtype=torch.bfloat16, quant_type="nf4"
            ).to("mps")
            x = torch.randn(8, 256, device="mps", dtype=torch.bfloat16, requires_grad=True)
            y = lin(x)
            (y * y).sum().backward()
            return y.clone(), x.grad.clone()

        y_nat, g_nat = run("0", False)
        y_fb, g_fb = run("1", False)
        assert torch.equal(y_nat, y_fb), "bias-free forward must be bit-identical across the toggle"
        assert torch.equal(g_nat, g_fb), "bias-free gradient must be bit-identical across the toggle"

        y_nat, g_nat = run("0", True)
        y_fb, g_fb = run("1", True)
        one_ulp = g_fb.float().abs().max().item() * 2**-7
        assert (g_nat.float() - g_fb.float()).abs().max().item() <= one_ulp
        assert torch.isfinite(g_nat).all()

    def test_gemm_4bit_unaligned_k_uses_fallback(self, monkeypatch):
        """K % 32 != 0 cannot take the native gemm (uint4 loads in the chunked dequant); it
        must fall back to dequant + F.linear and still be correct."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        def fail_if_called(*args, **kwargs):
            pytest.fail("native gemm_4bit must not be used when K % 32 != 0")

        monkeypatch.setattr(_mps_ops, "_gemm_4bit_native", fail_if_called)

        torch.manual_seed(1337)
        N, K, blocksize = 128, 80, 64  # K % 32 == 16
        A = torch.randn(2, 2, K, dtype=torch.float32)
        B = torch.randn(N, K, dtype=torch.float32)
        B_q, qs = bitsandbytes.functional.quantize_4bit(B, blocksize=blocksize, quant_type="nf4")
        B_q_mps, qs_mps = bitsandbytes.functional.quantize_4bit(B.to("mps"), blocksize=blocksize, quant_type="nf4")

        out_cpu = torch.ops.bitsandbytes.gemm_4bit(A, B_q, list(B.shape), qs.absmax, blocksize, "nf4")
        out_mps = torch.ops.bitsandbytes.gemm_4bit(
            A.to("mps"), B_q_mps, list(B.shape), qs_mps.absmax, blocksize, "nf4"
        )
        assert_parity(out_mps, out_cpu, torch.float32)

    def test_sync_discipline_interleave_stress(self):
        """Race stress for the cross-queue sync discipline (Phase M4). The native matmuls
        run on a private MTLCommandQueue, so correctness depends on two syncs:
        (a) torch.mps.synchronize() BEFORE dispatch -- torch's pending writes into A (the
            in-place copy_ below is enqueued on torch's stream) must be materialized
            before the native kernel reads A from the other queue;
        (b) waitUntilCompleted AFTER commit -- out must be complete before torch reads it.
        Every iteration enqueues a heavy chained matmul and makes the in-place write into
        A *depend* on it, so torch's write to A lands late on torch's queue; the native
        kernel on the other queue then reads A. With the pre-sync removed this fails
        30/30 iterations (verified empirically in Phase M4 by no-op'ing
        torch.mps.synchronize); with the discipline intact it must pass every time."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        torch.manual_seed(1337)
        dtype = torch.float16
        N, K, blocksize = 1024, 256, 64
        B = torch.randn(N, K, dtype=dtype)
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, blocksize, "nf4", torch.uint8)
        code = F.get_4bit_type("nf4", device="cpu", blocksize=blocksize)
        B_q_mps, absmax_mps, code_mps = B_q.to("mps"), absmax.to("mps"), code.to("mps")

        # Long-lived, reused buffers -- every iteration writes into these in place.
        Av_mps = torch.zeros(1, 1, K, dtype=dtype, device="mps")
        Am_mps = torch.zeros(8, K, dtype=dtype, device="mps")
        heavy = torch.randn(2048, 2048, dtype=dtype, device="mps")

        for _ in range(30):
            # torch-op phase: heavy chained GPU work, then in-place writes (dependent on
            # that work, so they land late) into the exact buffers the native kernels are
            # about to read. No explicit sync here -- the op implementations own the
            # sync discipline.
            h = heavy
            for _ in range(4):
                h = h @ heavy * 1e-4
            Av_cpu = torch.randn(1, 1, K, dtype=dtype)
            Am_cpu = torch.randn(8, K, dtype=dtype)
            Av_mps.copy_(Av_cpu.to("mps") + 0 * h[0, :K])
            Am_mps.copy_(Am_cpu.to("mps") + 0 * h[:8, :K])

            # native-op phase: fused gemv + native gemm read A from the private queue.
            out_v_mps = torch.ops.bitsandbytes.gemv_4bit(Av_mps, B_q_mps, B.shape, absmax_mps, code_mps, blocksize)
            out_m_mps = torch.ops.bitsandbytes.gemm_4bit(Am_mps, B_q_mps, list(B.shape), absmax_mps, blocksize, "nf4")

            # torch-read phase: consume the native outputs on torch's queue immediately.
            out_v_cpu = torch.ops.bitsandbytes.gemv_4bit(Av_cpu, B_q, B.shape, absmax, code, blocksize)
            out_m_cpu = torch.ops.bitsandbytes.gemm_4bit(Am_cpu, B_q, list(B.shape), absmax, blocksize, "nf4")
            assert_parity(out_v_mps * 2.0, out_v_cpu * 2.0, dtype)
            assert_parity(out_m_mps * 2.0, out_m_cpu * 2.0, dtype)

    @pytest.mark.parametrize(
        "op",
        ["quantize_blockwise", "dequantize_blockwise", "quantize_4bit", "dequantize_4bit", "gemv_4bit", "gemm_4bit"],
    )
    def test_graceful_fallback_when_native_absent(self, monkeypatch, op):
        """With the native handle forced off, every graduated op still works (pure-torch)."""
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        monkeypatch.setattr(_mps_ops, "_mps_native", None, raising=False)
        assert _mps_ops._native_available() is False

        torch.manual_seed(1337)
        code = F.create_dynamic_map().to(torch.float32)
        A = torch.randn(256, 256, dtype=torch.float32)

        if op == "quantize_blockwise":
            q_cpu, am_cpu = torch.ops.bitsandbytes.quantize_blockwise(A, code, 128)
            q_mps, am_mps = torch.ops.bitsandbytes.quantize_blockwise(A.to("mps"), code.to("mps"), 128)
            assert_bit_exact(q_mps, q_cpu)
            assert_parity(am_mps, am_cpu, torch.float32)
        elif op == "dequantize_blockwise":
            q, am = torch.ops.bitsandbytes.quantize_blockwise(A, code, 128)
            d_cpu = torch.ops.bitsandbytes.dequantize_blockwise(q, am, code, 128, torch.float32)
            d_mps = torch.ops.bitsandbytes.dequantize_blockwise(
                q.to("mps"), am.to("mps"), code.to("mps"), 128, torch.float32
            )
            assert_parity(d_mps, d_cpu, torch.float32)
        elif op == "quantize_4bit":
            q_cpu, am_cpu = torch.ops.bitsandbytes.quantize_4bit(A, 64, "nf4", torch.uint8)
            q_mps, am_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), 64, "nf4", torch.uint8)
            assert_bit_exact(q_mps, q_cpu)
            assert_parity(am_mps, am_cpu, torch.float32)
        elif op == "dequantize_4bit":
            q, am = torch.ops.bitsandbytes.quantize_4bit(A, 64, "nf4", torch.uint8)
            d_cpu = torch.ops.bitsandbytes.dequantize_4bit(q, am, 64, "nf4", (256, 256), torch.float32)
            d_mps = torch.ops.bitsandbytes.dequantize_4bit(
                q.to("mps"), am.to("mps"), 64, "nf4", (256, 256), torch.float32
            )
            assert_parity(d_mps, d_cpu, torch.float32)
        elif op == "gemv_4bit":
            Av = torch.randn(1, 1, 256, dtype=torch.float32)
            q, am = torch.ops.bitsandbytes.quantize_4bit(A, 64, "nf4", torch.uint8)
            code4 = F.get_4bit_type("nf4", device="cpu", blocksize=64)
            o_cpu = torch.ops.bitsandbytes.gemv_4bit(Av, q, (256, 256), am, code4, 64)
            o_mps = torch.ops.bitsandbytes.gemv_4bit(
                Av.to("mps"), q.to("mps"), (256, 256), am.to("mps"), code4.to("mps"), 64
            )
            assert_parity(o_mps, o_cpu, torch.float32)
        else:  # gemm_4bit
            # K=64 keeps fp32 accumulation-order noise (F.linear MPS vs CPU) inside the
            # documented atol; at K=256 a single element of this M=4 case lands at ~1.4e-5.
            Am = torch.randn(2, 2, 64, dtype=torch.float32)
            Bm = torch.randn(64, 64, dtype=torch.float32)
            q, am = torch.ops.bitsandbytes.quantize_4bit(Bm, 64, "nf4", torch.uint8)
            o_cpu = torch.ops.bitsandbytes.gemm_4bit(Am, q, [64, 64], am, 64, "nf4")
            o_mps = torch.ops.bitsandbytes.gemm_4bit(Am.to("mps"), q.to("mps"), [64, 64], am.to("mps"), 64, "nf4")
            assert_parity(o_mps, o_cpu, torch.float32)


class Test4bitParity:
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_quantize_4bit(self, dtype, quant_type, blocksize):
        torch.manual_seed(1337)
        A = torch.randn(256, 256, dtype=dtype)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), blocksize, quant_type, torch.uint8)

        assert q_mps.shape == q_cpu.shape
        assert q_mps.dtype == torch.uint8
        assert_bit_exact(q_mps, q_cpu)
        assert_parity(absmax_mps, absmax_cpu, torch.float32)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_dequantize_4bit(self, dtype, quant_type, blocksize):
        torch.manual_seed(1337)
        shape = (256, 256)
        A = torch.randn(shape, dtype=dtype)

        # Quantize once on CPU so both dequant paths see identical inputs.
        q, absmax = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)

        dq_cpu = torch.ops.bitsandbytes.dequantize_4bit(q, absmax, blocksize, quant_type, shape, dtype)
        dq_mps = torch.ops.bitsandbytes.dequantize_4bit(
            q.to("mps"), absmax.to("mps"), blocksize, quant_type, shape, dtype
        )

        assert dq_mps.shape == shape
        assert dq_mps.dtype == dtype
        assert_parity(dq_mps, dq_cpu, dtype)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", BLOCKSIZES)
    def test_roundtrip_reconstruction(self, dtype, quant_type, blocksize):
        """NF4/FP4 quantize->dequantize entirely on MPS reconstructs like the CPU oracle."""
        torch.manual_seed(1337)
        shape = (256, 256)
        A = torch.randn(shape, dtype=dtype)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)
        dq_cpu = torch.ops.bitsandbytes.dequantize_4bit(q_cpu, absmax_cpu, blocksize, quant_type, shape, dtype)

        A_mps = A.to("mps")
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_4bit(A_mps, blocksize, quant_type, torch.uint8)
        dq_mps = torch.ops.bitsandbytes.dequantize_4bit(q_mps, absmax_mps, blocksize, quant_type, shape, dtype)

        err_cpu = (dq_cpu.float() - A.float()).abs().mean().item()
        err_mps = (dq_mps.cpu().float() - A.float()).abs().mean().item()

        # 4-bit reconstruction of randn is ~6e-2 mean abs error; garbage would be ~1.0.
        assert err_mps < 0.15, f"MPS roundtrip error {err_mps} implausibly high"
        assert err_mps == pytest.approx(err_cpu, rel=0.02)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_roundtrip_partial_block(self, dtype, quant_type, blocksize):
        """Roundtrip parity when numel is not divisible by blocksize (tail block path)."""
        torch.manual_seed(1337)
        shape = (7, blocksize - 1)
        A = torch.randn(shape, dtype=dtype)

        q_cpu, absmax_cpu = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, torch.uint8)
        q_mps, absmax_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), blocksize, quant_type, torch.uint8)

        assert_bit_exact(q_mps, q_cpu)
        assert_parity(absmax_mps, absmax_cpu, torch.float32)

        dq_cpu = torch.ops.bitsandbytes.dequantize_4bit(q_cpu, absmax_cpu, blocksize, quant_type, shape, dtype)
        dq_mps = torch.ops.bitsandbytes.dequantize_4bit(q_mps, absmax_mps, blocksize, quant_type, shape, dtype)

        assert dq_mps.shape == shape
        assert torch.isfinite(dq_mps.cpu()).all()
        assert_parity(dq_mps, dq_cpu, dtype)


class TestMatmul4bitParity:
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [64, 256])
    def test_gemv_4bit(self, dtype, quant_type, blocksize):
        torch.manual_seed(1337)
        out_features, in_features = 1024, 256
        A = torch.randn(1, 1, in_features, dtype=dtype)
        B = torch.randn(out_features, in_features, dtype=dtype)

        # Quantize B once on CPU (quantization is bit-exact across devices).
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, blocksize, quant_type, torch.uint8)
        code = F.get_4bit_type(quant_type, device="cpu", blocksize=blocksize)

        out_cpu = torch.ops.bitsandbytes.gemv_4bit(A, B_q, B.shape, absmax, code, blocksize)
        out_mps = torch.ops.bitsandbytes.gemv_4bit(
            A.to("mps"), B_q.to("mps"), B.shape, absmax.to("mps"), code.to("mps"), blocksize
        )

        assert out_mps.shape == (1, 1, out_features)
        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("compress_statistics", [False, True], ids=id_formatter("compress_statistics"))
    @pytest.mark.parametrize("has_bias", [False, True], ids=id_formatter("has_bias"))
    def test_gemm_4bit(self, dtype, quant_type, compress_statistics, has_bias):
        torch.manual_seed(1337)
        N, K, blocksize = 64, 64, 64
        A = torch.randn(2, 2, K, dtype=dtype)
        B = torch.randn(N, K, dtype=dtype)
        bias = torch.randn(N, dtype=dtype) if has_bias else None

        # Quantize on each device via the public API; parity of the quantization
        # itself is covered by Test4bitParity.
        B_q, qs = bitsandbytes.functional.quantize_4bit(
            B, blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )
        B_q_mps, qs_mps = bitsandbytes.functional.quantize_4bit(
            B.to("mps"), blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )

        if compress_statistics:
            out_cpu = torch.ops.bitsandbytes.gemm_4bit(
                A,
                B_q,
                list(B.shape),
                qs.state2.absmax,
                blocksize,
                quant_type,
                bias=bias,
                absmax_8bit=qs.absmax,
                absmax_code=qs.state2.code,
                absmax_offset=qs.offset,
            )
            out_mps = torch.ops.bitsandbytes.gemm_4bit(
                A.to("mps"),
                B_q_mps,
                list(B.shape),
                qs_mps.state2.absmax,
                blocksize,
                quant_type,
                bias=bias.to("mps") if bias is not None else None,
                absmax_8bit=qs_mps.absmax,
                absmax_code=qs_mps.state2.code,
                absmax_offset=qs_mps.offset,
            )
        else:
            out_cpu = torch.ops.bitsandbytes.gemm_4bit(
                A, B_q, list(B.shape), qs.absmax, blocksize, quant_type, bias=bias
            )
            out_mps = torch.ops.bitsandbytes.gemm_4bit(
                A.to("mps"),
                B_q_mps,
                list(B.shape),
                qs_mps.absmax,
                blocksize,
                quant_type,
                bias=bias.to("mps") if bias is not None else None,
            )

        assert out_mps.shape == (2, 2, N)
        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)


class TestInt8Parity:
    """LLM.int8() ops on mps all resolve to the "default" (pure-torch) kernels."""

    # ---- int8_double_quant (formerly a known gap: NotImplementedError on mps and cpu) ----

    def test_int8_double_quant_hand_computed(self):
        """Independent of any implementation: values worked out by hand.

        col absmax = [4, 2], row absmax = [2, 4]. 1*127/4 = 31.75 -> 32; 1*127/2 = 63.5 -> 64
        (torch.round is half-to-even, and 64 is even); 0.5*127/4 = 15.875 -> 16.
        """
        A = torch.tensor([[1.0, -2.0], [4.0, 0.5]], dtype=torch.float16, device="mps")
        q_row, q_col, row_stats, col_stats, outlier_cols = torch.ops.bitsandbytes.int8_double_quant(A)

        assert q_row.tolist() == [[64, -127], [127, 16]]
        assert q_col.tolist() == [[32, -127], [127, 32]]
        assert row_stats.tolist() == [2.0, 4.0]
        assert col_stats.tolist() == [4.0, 2.0]
        assert q_row.dtype == q_col.dtype == torch.int8
        assert row_stats.dtype == col_stats.dtype == torch.float32
        assert outlier_cols is None  # threshold 0: no outlier handling at all

    # 2-D only: the default int8_vectorwise_quant this builds on does not handle N-D input
    # (upstream #2062). MatMul8bitLt flattens to 2-D before calling, so real use is 2-D.
    @pytest.mark.parametrize("threshold", [0.0, 6.0])
    @pytest.mark.parametrize("shape", [(64, 128), (300, 512)], ids=["64x128", "300x512"])
    def test_int8_double_quant(self, threshold, shape):
        torch.manual_seed(1337)
        A = torch.randn(*shape, dtype=torch.float16)
        if threshold > 0.0:
            A.view(-1, shape[-1])[3, 7] = 9.0  # outliers in two columns
            A.view(-1, shape[-1])[10, 50] = -12.0

        res_cpu = torch.ops.bitsandbytes.int8_double_quant(A.clone(), threshold=threshold)
        A_mps = A.to("mps")
        res_mps = torch.ops.bitsandbytes.int8_double_quant(A_mps, threshold=threshold)

        assert torch.equal(A_mps.cpu(), A)  # input is not left modified
        for name, m, c in zip(["q_row", "q_col", "row_stats", "col_stats"], res_mps[:4], res_cpu[:4]):
            assert m.dtype == c.dtype, name
            assert torch.equal(m.cpu(), c), name
        if threshold > 0.0:
            assert sorted(res_mps[4].cpu().tolist()) == [7, 50]
            assert torch.equal(res_mps[4].cpu(), res_cpu[4])
            # outliers are excluded from the column stats, and their column codes are zeroed
            assert res_mps[1].view(-1, shape[-1]).cpu()[3, 7] == 0
        else:
            assert res_mps[4] is None and res_cpu[4] is None

    def test_linear8bitlt_trains_with_fp16_weights(self):
        """The user-visible bug: training an 8-bit layer's own weights crashed on mps.

        MatMul8bitLt needs int8_double_quant whenever the weight requires grad
        (has_fp16_weights=True); the frozen-weight path never calls it. Check the weight
        gradient against a plain fp32 reference: int8 quantization of both factors costs
        about a percent, so a wrong (or transposed) gradient would be far off.
        """
        torch.manual_seed(1337)
        lin = bitsandbytes.nn.Linear8bitLt(256, 128, has_fp16_weights=True, threshold=6.0).to("mps")
        W = lin.weight.detach().float().clone()
        x = torch.randn(32, 256, device="mps", dtype=torch.float16)
        g = torch.randn(32, 128, device="mps", dtype=torch.float16)

        lin(x).backward(g)

        assert lin.weight.grad is not None
        ref = g.float().t() @ x.float()
        rel = (lin.weight.grad.float() - ref).norm() / ref.norm()
        assert rel < 0.05, f"relative error {rel:.4f}"
        assert torch.equal(lin.weight.detach().float(), W)  # backward must not touch the weight

    def test_int8_linear_matmul(self):
        torch.manual_seed(1337)
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8)

        out_cpu = torch.ops.bitsandbytes.int8_linear_matmul(A, B)
        out_mps = torch.ops.bitsandbytes.int8_linear_matmul(A.to("mps"), B.to("mps"))

        assert out_mps.dtype == torch.int32
        # int32 accumulations of int8 products are exactly representable in fp32
        # at these sizes; results must match exactly.
        assert torch.equal(out_mps.cpu(), out_cpu)

    def test_int8_linear_matmul_out(self):
        torch.manual_seed(1337)
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8)

        out_cpu = torch.empty((10, 30), dtype=torch.int32)
        torch.ops.bitsandbytes.int8_linear_matmul.out(A, B, out_cpu)

        out_mps = torch.empty((10, 30), dtype=torch.int32, device="mps")
        torch.ops.bitsandbytes.int8_linear_matmul.out(A.to("mps"), B.to("mps"), out_mps)

        assert torch.equal(out_mps.cpu(), out_cpu)

    @pytest.mark.parametrize("threshold", [0.0, 6.0])
    def test_int8_vectorwise_quant(self, threshold):
        torch.manual_seed(1337)
        A = torch.randn(10, 20, dtype=torch.float16)
        A[1][0] = 1000.0  # outlier

        q_cpu, stats_cpu, outliers_cpu = torch.ops.bitsandbytes.int8_vectorwise_quant(A.clone(), threshold=threshold)
        q_mps, stats_mps, outliers_mps = torch.ops.bitsandbytes.int8_vectorwise_quant(
            A.clone().to("mps"), threshold=threshold
        )

        assert torch.equal(q_mps.cpu(), q_cpu)
        assert_parity(stats_mps, stats_cpu, torch.float32)
        if threshold > 0.0:
            assert outliers_mps is not None
            assert torch.equal(outliers_mps.cpu(), outliers_cpu)
        else:
            assert outliers_mps is None

    def test_int8_vectorwise_dequant(self):
        torch.manual_seed(1337)
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8)
        stats = torch.rand(10, dtype=torch.float32) * 5

        out_cpu = torch.ops.bitsandbytes.int8_vectorwise_dequant(A, stats)
        out_mps = torch.ops.bitsandbytes.int8_vectorwise_dequant(A.to("mps"), stats.to("mps"))

        assert_parity(out_mps, out_cpu, torch.float32)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    def test_int8_mm_dequant(self, dtype):
        torch.manual_seed(1337)
        A = torch.randint(-1000, 1000, (32, 32), dtype=torch.int32)
        row_stats = torch.rand(32, dtype=torch.float32) * 3
        col_stats = torch.rand(32, dtype=torch.float32) * 3

        out_cpu = torch.ops.bitsandbytes.int8_mm_dequant(A, row_stats, col_stats, dtype=dtype)
        out_mps = torch.ops.bitsandbytes.int8_mm_dequant(
            A.to("mps"), row_stats.to("mps"), col_stats.to("mps"), dtype=dtype
        )

        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("has_bias", [False, True], ids=id_formatter("has_bias"))
    def test_int8_scaled_mm(self, dtype, has_bias):
        torch.manual_seed(1337)
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8)
        row_stats = torch.rand(10, dtype=torch.float32)
        col_stats = torch.rand(30, dtype=torch.float32)
        bias = torch.randn(30, dtype=dtype) if has_bias else None

        out_cpu = torch.ops.bitsandbytes.int8_scaled_mm(A, B, row_stats, col_stats, bias=bias, dtype=dtype)
        out_mps = torch.ops.bitsandbytes.int8_scaled_mm(
            A.to("mps"),
            B.to("mps"),
            row_stats.to("mps"),
            col_stats.to("mps"),
            bias=bias.to("mps") if bias is not None else None,
            dtype=dtype,
        )

        assert out_mps.dtype == dtype
        assert_parity(out_mps, out_cpu, dtype)


def _run_optimizer_32bit_both_devices(optimizer_name: str, weight_decay: float, steps=(1, 2, 3)):
    torch.manual_seed(1337)
    g = torch.randn(256, dtype=torch.float32)
    p = torch.randn(256, dtype=torch.float32)
    state1 = torch.zeros(256, dtype=torch.float32)
    state2 = torch.zeros(256, dtype=torch.float32) if optimizer_name == "adam" else None

    g_mps = g.to("mps")
    p_mps = p.clone().to("mps")
    state1_mps = state1.clone().to("mps")
    state2_mps = state2.clone().to("mps") if state2 is not None else None

    for step in steps:
        args = (0.0, 0.0, 0.9, 0.999, 0.0, 0.0, 1e-8, weight_decay, step, 1e-3, 1.0)
        torch.ops.bitsandbytes.optimizer_update_32bit(optimizer_name, g, p, state1, state2, None, *args)
        torch.ops.bitsandbytes.optimizer_update_32bit(
            optimizer_name, g_mps, p_mps, state1_mps, state2_mps, None, *args
        )

    return (p, state1, state2), (p_mps, state1_mps, state2_mps)


class TestOptimizerParity:
    @pytest.mark.parametrize("optimizer_name", ["adam", "momentum", "rmsprop", "lion"])
    def test_optimizer_update_32bit(self, optimizer_name):
        # On mps this resolves to the "default" (pure-torch) kernel; the cpu oracle
        # runs the dedicated "cpu" kernel from backends/cpu/ops.py.
        # lion + weight_decay>0 parity is covered separately by
        # test_lion_weight_decay_decoupled_parity below; keep wd=0 here to avoid
        # redundant coverage.
        weight_decay = 0.0 if optimizer_name == "lion" else 0.01
        (p, state1, state2), (p_mps, state1_mps, state2_mps) = _run_optimizer_32bit_both_devices(
            optimizer_name, weight_decay
        )

        assert_parity(p_mps, p, torch.float32)
        assert_parity(state1_mps, state1, torch.float32)
        if state2 is not None:
            assert_parity(state2_mps, state2, torch.float32)

    def test_lion_weight_decay_decoupled_parity(self):
        """Regression: lion + weight_decay agrees across backends on mps.

        This was previously a strict-xfail documenting a real divergence -- the
        'default' kernel (used on mps) applied COUPLED weight decay for lion
        (g += p*wd), while the 'cpu' and CUDA kernels applied DECOUPLED decay
        (p *= 1 - lr*wd), matching the Lion paper. The default backend was the
        outlier; it was fixed to be decoupled (#1992 / #1993), so mps and the cpu
        oracle now match. See docs/apple_silicon/MPS_STATUS.md.
        """
        (p, state1, _), (p_mps, state1_mps, _) = _run_optimizer_32bit_both_devices("lion", weight_decay=0.01)

        assert_parity(p_mps, p, torch.float32)
        assert_parity(state1_mps, state1, torch.float32)


# 8-bit blockwise optimizer state layout constants (fixed by the op contract).
_OPT8BIT_BLOCKSIZE = 256
_OPT8BIT_2STATE = ("adam", "lamb", "ademamix")
_OPT8BIT_NATIVE = ("momentum", "rmsprop", "adagrad", "adam", "lion", "ademamix")


def _make_optimizer_8bit_inputs(optimizer_name: str, dtype: torch.dtype, device: str, n: int = 4096):
    """Seeded op inputs for optimizer_update_8bit_blockwise, identical across devices.

    Everything is generated on cpu from a fixed seed and then moved, so cpu and mps
    runs start from bit-identical tensors. State layout mirrors
    ``Optimizer2State/Optimizer1State.init_state``: uint8 zero codes, fp32 zero
    per-block absmax, signed dynamic qmap for state1 and unsigned for state2
    (second moments are non-negative). AdEMAMix stacks state1 as [m1, m2] with a
    (2, blocks) absmax1.
    """
    torch.manual_seed(1337)
    blocks = -(n // -_OPT8BIT_BLOCKSIZE)  # ceil: n need not be a multiple of the blocksize

    g = torch.randn(n, dtype=dtype)
    p = torch.randn(n, dtype=dtype)

    if optimizer_name == "ademamix":
        state1 = torch.zeros(2, n, dtype=torch.uint8)
        absmax1 = torch.zeros(2, blocks, dtype=torch.float32)
    else:
        state1 = torch.zeros(n, dtype=torch.uint8)
        absmax1 = torch.zeros(blocks, dtype=torch.float32)
    qmap1 = F.create_dynamic_map(signed=True).to(torch.float32)

    if optimizer_name in _OPT8BIT_2STATE:
        state2 = torch.zeros(n, dtype=torch.uint8)
        absmax2 = torch.zeros(blocks, dtype=torch.float32)
        qmap2 = F.create_dynamic_map(signed=False).to(torch.float32)
    else:
        state2, absmax2, qmap2 = None, None, None

    move = lambda t: t.to(device) if t is not None else None
    return tuple(move(t) for t in (g, p, state1, state2, qmap1, qmap2, absmax1, absmax2))


def _dequant_state(codes, absmax, qmap):
    if codes is None:
        return None
    if absmax.ndim == 2:  # ademamix stacked [m1, m2]; keyed off absmax, since codes
        # simply mirror the param shape (a 2-D param gives 2-D codes with 1-D absmax)
        return torch.stack(
            [
                torch.ops.bitsandbytes.dequantize_blockwise(
                    codes[i], absmax[i], qmap, _OPT8BIT_BLOCKSIZE, torch.float32
                )
                for i in range(codes.shape[0])
            ]
        )
    return torch.ops.bitsandbytes.dequantize_blockwise(codes, absmax, qmap, _OPT8BIT_BLOCKSIZE, torch.float32)


def _run_optimizer_8bit_blockwise_both_devices(
    optimizer_name: str, dtype: torch.dtype, steps=(1, 2, 3, 4, 5), n: int = 4096
):
    """Run the raw op for several steps on cpu and mps from identical seeded inputs.

    Returns {device: (p, dequant_state1, dequant_state2, absmax1, absmax2)}.
    """
    results = {}
    for device in ("cpu", "mps"):
        g, p, state1, state2, qmap1, qmap2, absmax1, absmax2 = _make_optimizer_8bit_inputs(
            optimizer_name, dtype, device, n=n
        )
        for step in steps:
            # A fresh gradient each step (seeded, identical on both devices). With one constant
            # gradient the momentum always shares the gradient's sign, which hides any bug that
            # uses the gradient where the momentum belongs (e.g. lion's sign(update)).
            if step > steps[0]:
                gen = torch.Generator().manual_seed(1000 + step)
                g.copy_(torch.randn(g.shape, generator=gen).to(dtype))
            torch.ops.bitsandbytes.optimizer_update_8bit_blockwise(
                optimizer_name,
                g,
                p,
                state1,
                state2,
                0.9,  # beta1
                0.999,  # beta2
                0.9999,  # beta3 (ademamix)
                5.0,  # alpha (ademamix)
                1e-8,  # eps
                step,
                1e-3,  # lr
                qmap1,
                qmap2,
                absmax1,
                absmax2,
                0.01,  # weight_decay
                1.0,  # gnorm_scale
            )
        results[device] = (
            p,
            _dequant_state(state1, absmax1, qmap1),
            _dequant_state(state2, absmax2, qmap2),
            absmax1,
            absmax2,
        )
    return results


class TestOptimizer8bitBlockwiseParity:
    """Phase O1/O2: optimizer_update_8bit_blockwise runs on mps and matches the cpu oracle.

    The cpu run resolves to the dedicated "cpu" kernel (backends/cpu/ops.py). The mps run
    resolves to the "mps" registration: the fused native Metal kernel for adam/lion when the
    native library is built (Phase O2), else the device-agnostic pure-torch "default" kernel
    (Phase O1) -- which also remains the fallback for the other optimizers. All implement the
    same reference math. The assertions are tolerance-based, NOT bit-exact: the state
    round-trips through 8-bit quantization, and the native Metal kernel is allowed to diverge
    in ulps (fp32-internal, -fno-fast-math) as long as it stays inside PARITY_TOLERANCE.
    """

    @pytest.fixture(autouse=True)
    def _exact_cpu_requantize(self, monkeypatch):
        """Make the cpu oracle re-quantize its state exactly.

        The cpu kernel re-quantizes the updated state via torch.ops quantize_blockwise. When
        libbitsandbytes_cpu is loaded, that resolves to the C kernel that snaps to a 65536-point
        LUT first -- the approximate oracle behind the 26 known quantize_blockwise failures (see
        MPS_STATUS.md "Testing traps"). It flips a state code by a bucket on some elements, and
        the param drifts from there. Route just that step through the mps quantize_blockwise,
        which is exact (bit-exact vs a float64 reference), so the oracle is the same with or
        without the cpu library. The optimizer arithmetic itself stays the cpu kernel's.
        """
        import bitsandbytes.backends.cpu.ops as cpu_ops

        def exact(A_fp32, code, absmax_out, out_uint8, blocksize):
            q, am = torch.ops.bitsandbytes.quantize_blockwise(A_fp32.to("mps"), code.to("mps"), blocksize)
            out_uint8.copy_(q.cpu())
            absmax_out.copy_(am.cpu())

        monkeypatch.setattr(cpu_ops, "_quant_blockwise_fp32_direct", exact)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize(
        "optimizer_name", ["adam", "momentum", "rmsprop", "lion", "adagrad", "ademamix"], ids=id_formatter("opt")
    )
    def test_optimizer_update_8bit_blockwise(self, optimizer_name, dtype):
        results = _run_optimizer_8bit_blockwise_both_devices(optimizer_name, dtype)

        p_cpu, s1_cpu, s2_cpu, am1_cpu, am2_cpu = results["cpu"]
        p_mps, s1_mps, s2_mps, am1_mps, am2_mps = results["mps"]

        assert_parity(p_mps, p_cpu, dtype)
        # Dequantized state is compared at the run's compute-dtype tolerance, not
        # fp32-tight: with fp16/bf16 grads, a state value can land exactly on a
        # quantization-bucket midpoint, and a 1-ulp cpu-vs-mps fp32 difference then
        # flips it by one bucket (measured: 2/4096 elements for bf16 adam, abs diff
        # ~2e-4). absmax stays fp32-tight -- it never round-trips through 8 bits.
        assert_parity(s1_mps, s1_cpu, dtype)
        assert_parity(am1_mps, am1_cpu, torch.float32)
        if s2_cpu is not None:
            assert_parity(s2_mps, s2_cpu, dtype)
            assert_parity(am2_mps, am2_cpu, torch.float32)

    @pytest.mark.parametrize("optim_name", ["Adam8bit", "Lion8bit"])
    def test_optimizer_8bit_end_to_end(self, optim_name):
        """Full bnb.optim.{Adam8bit,Lion8bit} steps agree between cpu and mps.

        Exercises the real optimizer stack (init_state -> F.optimizer_update_8bit_blockwise
        -> the torch.ops dispatch), not just the raw op. Param must be >= 4096 elements,
        the default min_8bit_size, or the optimizer silently falls back to 32-bit state.
        """
        import bitsandbytes as bnb

        optim_cls = getattr(bnb.optim, optim_name)

        torch.manual_seed(42)
        p0 = torch.randn(64, 64, dtype=torch.float32)
        grads = [torch.randn(64, 64, dtype=torch.float32) for _ in range(3)]

        results = {}
        for device in ("cpu", "mps"):
            p = torch.nn.Parameter(p0.clone().to(device))
            optim = optim_cls([p], lr=1e-3)
            for grad in grads:
                p.grad = grad.to(device)
                optim.step()
            state = optim.state[p]
            assert state["state1"].dtype == torch.uint8, "expected 8-bit state (numel >= min_8bit_size)"
            results[device] = (
                p.detach(),
                _dequant_state(state["state1"], state["absmax1"], state["qmap1"]),
                state["absmax1"],
            )

        p_cpu, s1_cpu, am1_cpu = results["cpu"]
        p_mps, s1_mps, am1_mps = results["mps"]

        assert_parity(p_mps, p_cpu, torch.float32)
        assert_parity(s1_mps, s1_cpu, torch.float32)
        assert_parity(am1_mps, am1_cpu, torch.float32)

    # ---- Phases O2-O3: fused native Metal kernel (all six optimizers) ----

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    @pytest.mark.parametrize("optimizer_name", _OPT8BIT_NATIVE, ids=id_formatter("opt"))
    def test_optimizer_8bit_native_fused(self, optimizer_name, dtype, monkeypatch):
        """Every native optimizer routes through the fused Metal kernel (asserted via a spy, not
        assumed -- mirrors test_gemv_4bit_native_fused) and match the cpu oracle within the
        documented per-dtype tolerances. fp32 is the meaningful gate: the fp16/bf16
        tolerances are loose enough to hide update-math bugs, the fp32 ones are not."""
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        calls = []
        orig = _mps_ops._optimizer_update_8bit_blockwise_native

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(_mps_ops, "_optimizer_update_8bit_blockwise_native", spy)

        results = _run_optimizer_8bit_blockwise_both_devices(optimizer_name, dtype)

        assert calls, f"{optimizer_name} did not route through the fused native Metal optimizer kernel"

        p_cpu, s1_cpu, s2_cpu, am1_cpu, am2_cpu = results["cpu"]
        p_mps, s1_mps, s2_mps, am1_mps, am2_mps = results["mps"]

        assert_parity(p_mps, p_cpu, dtype)
        assert_parity(s1_mps, s1_cpu, dtype)
        assert_parity(am1_mps, am1_cpu, torch.float32)
        if s2_cpu is not None:
            assert_parity(s2_mps, s2_cpu, dtype)
            assert_parity(am2_mps, am2_cpu, torch.float32)

    @pytest.mark.parametrize("optimizer_name", _OPT8BIT_NATIVE, ids=id_formatter("opt"))
    def test_optimizer_8bit_native_tail_block(self, optimizer_name, monkeypatch):
        """A final partial block (n = 16 full blocks + 100) takes the kernel's tail path.

        The default n=4096 is an exact multiple of 256, so no other test reaches the tail
        branch (clamped absmax, direct divide, threads past n idle through the reductions).
        fp32, so the tight tolerance gates it.
        """
        _require_native()
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")
        calls = []
        orig = _mps_ops._optimizer_update_8bit_blockwise_native
        monkeypatch.setattr(
            _mps_ops, "_optimizer_update_8bit_blockwise_native", lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        )

        results = _run_optimizer_8bit_blockwise_both_devices(optimizer_name, torch.float32, n=16 * 256 + 100)

        assert calls, f"{optimizer_name} did not route through the native kernel"
        p_cpu, s1_cpu, s2_cpu, am1_cpu, am2_cpu = results["cpu"]
        p_mps, s1_mps, s2_mps, am1_mps, am2_mps = results["mps"]
        assert_parity(p_mps, p_cpu, torch.float32)
        assert_parity(s1_mps, s1_cpu, torch.float32)
        assert_parity(am1_mps, am1_cpu, torch.float32)
        if s2_cpu is not None:
            assert_parity(s2_mps, s2_cpu, torch.float32)
            assert_parity(am2_mps, am2_cpu, torch.float32)

    @pytest.mark.parametrize("optimizer_name", ["lamb", "lars"], ids=id_formatter("opt"))
    def test_optimizer_8bit_unsupported_uses_fallback(self, optimizer_name, monkeypatch):
        """Optimizers without a native path must NOT touch the native kernel; they take the
        O1 pure-torch default impl and still match the cpu oracle (fallback never regresses).
        lamb/lars need norms computed outside this kernel, so they stay on the fallback."""
        if _mps_ops is None:
            pytest.skip("mps backend ops not importable.")

        def fail_if_called(*args, **kwargs):
            pytest.fail(f"native optimizer kernel must not be used for {optimizer_name}")

        monkeypatch.setattr(_mps_ops, "_optimizer_update_8bit_blockwise_native", fail_if_called)

        results = _run_optimizer_8bit_blockwise_both_devices(optimizer_name, torch.float32)

        p_cpu, s1_cpu, _, am1_cpu, _ = results["cpu"]
        p_mps, s1_mps, _, am1_mps, _ = results["mps"]

        assert_parity(p_mps, p_cpu, torch.float32)
        assert_parity(s1_mps, s1_cpu, torch.float32)
        assert_parity(am1_mps, am1_cpu, torch.float32)


class TestRouting:
    """Which implementation each op picks on mps (spies, not timing).

    Measured basis (docs/apple_silicon/MPS_STATUS.md): when the Hugging Face Hub kernel is
    available it is bit-exact and faster than native for dequantize_4bit and for quantize_4bit
    NF4 with an even element count; its FP4 quantize rounds +-0.6667 down to +-0.5, so FP4 never
    uses it; its gemv is outside the parity tolerances, so gemv stays native. Small
    dequantize_blockwise calls run in pure torch, which beats the native kernel's per-call sync.
    """

    @staticmethod
    def _spy_hub(monkeypatch):
        if _mps_ops is None or _mps_ops._get_kernel() is None:
            pytest.skip("Hugging Face Hub kernel not available (needs macOS 26+ and the `kernels` package).")
        k = _mps_ops._get_kernel()
        calls = []

        class Spy:
            def __getattr__(self, name):
                fn = getattr(k, name)
                return lambda *a, **kw: (calls.append(name), fn(*a, **kw))[1]

        monkeypatch.setattr(_mps_ops, "_get_kernel", lambda: Spy())
        return calls

    @pytest.mark.parametrize(
        "quant_type,n,uses_hub",
        [("nf4", 4096, True), ("nf4", 4095, False), ("fp4", 4096, False)],
        ids=["nf4-even", "nf4-odd", "fp4"],
    )
    def test_quantize_4bit(self, monkeypatch, quant_type, n, uses_hub):
        calls = self._spy_hub(monkeypatch)
        torch.manual_seed(1337)
        A = torch.randn(n)
        q_cpu, am_cpu = torch.ops.bitsandbytes.quantize_4bit(A, 64, quant_type, torch.uint8)
        q_mps, am_mps = torch.ops.bitsandbytes.quantize_4bit(A.to("mps"), 64, quant_type, torch.uint8)
        assert ("quantize_4bit" in calls) is uses_hub
        assert_bit_exact(q_mps, q_cpu)
        assert torch.equal(am_mps.cpu(), am_cpu)

    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=describe_dtype)
    def test_dequantize_4bit_uses_hub(self, monkeypatch, quant_type, dtype):
        calls = self._spy_hub(monkeypatch)
        torch.manual_seed(1337)
        q, am = torch.ops.bitsandbytes.quantize_4bit(torch.randn(64, 65), 64, quant_type, torch.uint8)
        ref = torch.ops.bitsandbytes.dequantize_4bit(q, am, 64, quant_type, [64, 65], dtype)
        out = torch.ops.bitsandbytes.dequantize_4bit(q.to("mps"), am.to("mps"), 64, quant_type, [64, 65], dtype)
        assert "dequantize_4bit" in calls
        assert torch.equal(out.cpu(), ref)

    @pytest.mark.parametrize("n,uses_native", [(1 << 16, False), ((1 << 21) + 256, True)], ids=["small", "large"])
    def test_dequantize_blockwise_size_routing(self, monkeypatch, n, uses_native):
        _require_native()
        calls = []
        real = _mps_ops._dequantize_blockwise_native
        monkeypatch.setattr(
            _mps_ops, "_dequantize_blockwise_native", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1]
        )
        code = F.create_dynamic_map().to(torch.float32)
        A = torch.randint(0, 256, (n,), dtype=torch.uint8)
        am = torch.rand(-(n // -256))
        ref = torch.ops.bitsandbytes.dequantize_blockwise(A, am, code, 256, torch.float32)
        out = torch.ops.bitsandbytes.dequantize_blockwise(
            A.to("mps"), am.to("mps"), code.to("mps"), 256, torch.float32
        )
        assert bool(calls) is uses_native
        assert torch.equal(out.cpu(), ref)

    def test_gemv_stays_native(self, monkeypatch):
        calls = self._spy_hub(monkeypatch)
        _require_native()
        torch.manual_seed(1337)
        W = torch.randn(512, 1024, dtype=torch.float16)
        q, st = F.quantize_4bit(W, blocksize=64, quant_type="nf4", compress_statistics=False)
        A = torch.randn(1, 1024, dtype=torch.float16)
        torch.ops.bitsandbytes.gemv_4bit(
            A.to("mps"), q.to("mps"), [512, 1024], st.absmax.to("mps"), st.code.to("mps"), 64
        )
        assert "gemv_4bit" not in calls


class TestKnownGapsOnMps:
    """Ops with no "mps" and no "default" registration must fail loudly on mps.

    These document the current coverage gaps (see docs/apple_silicon/MPS_STATUS.md).
    If one of these tests starts failing because the op now *works* on mps, an
    implementation has been registered: move the op into the parity tests above and
    update MPS_STATUS.md.
    """

    # NOTE: optimizer_update_8bit_blockwise used to be pinned here as a known gap.
    # As of Phase O1 it has a device-agnostic "default" registration (pure torch),
    # so it no longer raises on mps -- see TestOptimizer8bitBlockwiseParity above.

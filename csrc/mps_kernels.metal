#include <metal_stdlib>
using namespace metal;

// Hand-written blockwise quant/dequant kernels, written to match the CPU/default reference
// in bitsandbytes/backends/default/ops.py bit-for-bit.
//
// Shared reference conventions (see quantize_blockwise / quantize_4bit in default/ops.py):
//   - Per-block absmax = max(|A[i]|) over the block.
//   - FULL blocks (length == blocksize): stored absmax is the raw (unclamped) max, and
//     scaling is reciprocal-then-multiply: scaled = A * (1 / max(absmax, 1e-38)).
//   - The TAIL block (the last block when n % blocksize != 0, length < blocksize): stored
//     absmax is max clamped to 1e-38, and scaling is a DIRECT divide: scaled = A / absmax.
//     This asymmetry is in the reference; reproducing it is required for bit-exact absmax
//     and codes on partial-block inputs.
//   - scaled is clamped to [-1, 1] before the code lookup.
//   - Code lookup reproduces torch.bucketize(..., right=False): searchsorted-left, i.e. the
//     number of bounds strictly less than `scaled`.
//
// The metallib is compiled with -fno-fast-math (see CMakeLists.txt) so division is correctly
// rounded and no FMA contraction occurs -- this is what keeps bucket selection identical to
// the CPU oracle.

// searchsorted-left over `n_bounds` ascending bounds; returns an index in [0, n_bounds].
static inline uint searchsorted_left(float scaled, device const float* bounds, uint n_bounds) {
    uint lo = 0;
    uint hi = n_bounds;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if (bounds[mid] < scaled) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---- 8-bit blockwise quantize: A (float32) -> out (uint8 codes) + absmax (float32) ----
kernel void quantize_blockwise(
    device const float* code [[buffer(0)]],  // 256-entry sorted code table
    device const float* A [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device float* absmax [[buffer(3)]],
    constant ulong& n [[buffer(4)]],
    constant uint& blocksize [[buffer(5)]],
    uint block_id [[thread_position_in_grid]]
) {
    // 64-bit base offset so n may exceed 2^32; per-element loops below stay block-local uint.
    const ulong start = (ulong)block_id * (ulong)blocksize;
    if (start >= n) {
        return;
    }
    const uint len = (uint)min((ulong)blocksize, n - start);
    const bool is_tail = len < blocksize;
    device const float* Ab = A + start;
    device uchar* outb = out + start;

    float amax = 0.0f;
    for (uint i = 0; i < len; ++i) {
        amax = fmax(amax, fabs(Ab[i]));
    }

    // Tail block stores clamped absmax and divides; full block stores raw and reciprocal-multiplies.
    const float stored = is_tail ? fmax(amax, 1e-38f) : amax;
    absmax[block_id] = stored;
    const float inv = 1.0f / fmax(amax, 1e-38f);

    for (uint i = 0; i < len; ++i) {
        const float scaled = clamp(is_tail ? (Ab[i] / stored) : (Ab[i] * inv), -1.0f, 1.0f);
        // 255 midpoint bounds of the 256-entry code table, computed on the fly.
        uint lo = 0;
        uint hi = 255;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            const float bound = (code[mid] + code[mid + 1]) * 0.5f;
            if (bound < scaled) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        outb[i] = (uchar)lo;
    }
}

// ---- 8-bit blockwise dequantize: A (uint8 codes) + absmax -> out (float32) ----
// out[i] = code[A[i]] * absmax[i / blocksize]. The Python wrapper casts fp32 out to the
// requested dtype (matching the reference's trailing .to(dtype)).
kernel void dequantize_blockwise(
    device const float* code [[buffer(0)]],  // 256-entry code table
    device const uchar* A [[buffer(1)]],
    device const float* absmax [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ulong& n [[buffer(4)]],
    constant uint& blocksize [[buffer(5)]],
    uint block_id [[thread_position_in_grid]]
) {
    // 64-bit base offset so n may exceed 2^32; per-element loops below stay block-local uint.
    const ulong start = (ulong)block_id * (ulong)blocksize;
    if (start >= n) {
        return;
    }
    const uint len = (uint)min((ulong)blocksize, n - start);
    const float am = absmax[block_id];
    device const uchar* Ab = A + start;
    device float* outb = out + start;
    for (uint i = 0; i < len; ++i) {
        outb[i] = code[Ab[i]] * am;
    }
}

// ---- 4-bit blockwise dequantize (NF4/FP4): packed A -> out (float32) ----
// Nibble layout matches the reference: high nibble -> even output index, low nibble -> odd.
//   out[j] = code4[nibble_j] * absmax[j / blocksize]
kernel void dequantize_4bit(
    device const float* code [[buffer(0)]],  // 16-entry 4-bit code (NF4 or FP4)
    device const uchar* A [[buffer(1)]],     // packed nibbles, ceil(n/2) bytes
    device const float* absmax [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ulong& n [[buffer(4)]],
    constant uint& blocksize [[buffer(5)]],
    uint block_id [[thread_position_in_grid]]
) {
    // 64-bit base offset so n may exceed 2^32; per-element loops below stay block-local uint.
    const ulong start = (ulong)block_id * (ulong)blocksize;
    if (start >= n) {
        return;
    }
    const uint len = (uint)min((ulong)blocksize, n - start);
    const float am = absmax[block_id];
    // Shift by start's parity so nibble selection follows the GLOBAL index even when
    // blocksize (and so start) is odd: element start+j lives in byte (start+j)/2.
    const uint par = (uint)(start & 1ul);
    device const uchar* Ab = A + (start >> 1);
    device float* outb = out + start;
    for (uint j = 0; j < len; ++j) {
        const uint g = j + par;
        const uchar byte = Ab[g >> 1];
        const uchar nib = ((g & 1u) == 0u) ? (byte >> 4) : (byte & 0x0Fu);
        outb[j] = code[nib] * am;
    }
}

// ---- Fused 4-bit gemv (NF4/FP4): out[n] = sum_k A[k] * dequant(B[n,k]) ----
// One threadgroup = one SIMD-group (32 threads) per output element n. Threads stride over
// the packed row in uint4 units (16 bytes = 32 elements), dequantize in registers, and
// accumulate the dot product in fp32; a simd_sum reduction produces out[n]. Packed B is
// never materialized as a dequantized tensor -- this is the Phase M2 bandwidth win over
// dequant + F.linear.
//
// Preconditions enforced by the Python router (fallback used otherwise):
//   - K % 32 == 0, so every packed row (K/2 bytes) is 16-byte aligned and uint4 loads are
//     valid for every n.
//   - blocksize is a power of two (>= 32); `bs_shift` = log2(blocksize). Because K % 32 == 0
//     and blocksize is a multiple of 32, a 32-element chunk never straddles an absmax block,
//     so absmax is loaded once per chunk.
//
// Numeric parity with the CPU oracle (dequantize to A.dtype, then F.linear): the dequantized
// weight code[nib] * absmax is computed in fp32 and then ROUNDED to the activation dtype T
// before the multiply, reproducing the reference's `.to(dtype)` on B_dq. A is read in its
// native dtype (upcast to fp32 is exact) and accumulation is fp32; only accumulation ORDER
// differs from the oracle, which is what the documented per-dtype tolerances absorb. The
// final sum is rounded to T on store, matching F.linear's output dtype.
//
// One kernel per activation dtype (fp32/fp16/bf16) so A and out bind in torch's own dtype:
// the Python wrapper then launches ZERO torch cast kernels per call.
template <typename T>
static inline void gemv_4bit_body(
    device const float* code,
    device const uchar* B,
    device const float* absmax,
    device const T* A,
    device T* out,
    uint K,
    uint bs_shift,
    uint n,
    uint lane) {
    const ulong row_base = (ulong)n * (ulong)K;  // flattened element index of B[n, 0]
    device const uint4* Brow = (device const uint4*)(B + (row_base >> 1));
    const uint chunks = K >> 5;  // 32 elements (16 packed bytes) per chunk

    // Four independent accumulators (one per uint word of the chunk) break the serial fma
    // dependency chain; the kernel is ALU/latency-bound, not memory-bound, so this matters.
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint c = lane; c < chunks; c += 32u) {
        const uint4 packed = Brow[c];
        const uint k0 = c << 5;
        // The whole chunk lives in one absmax block (see preconditions above).
        const float am = absmax[(row_base + k0) >> bs_shift];

#pragma unroll
        for (uint w = 0; w < 4; ++w) {
            const uint word = packed[w];
            const uint kw = k0 + (w << 3);
            float acc_hi = 0.0f;
            float acc_lo = 0.0f;
            // Little-endian: byte b of `word` is packed byte index (kw/2 + b), holding
            // elements kw + 2b (high nibble) and kw + 2b + 1 (low nibble).
#pragma unroll
            for (uint b = 0; b < 4; ++b) {
                const uint byte = (word >> (b << 3)) & 0xFFu;
                const uint k = kw + (b << 1);
                const float w_hi = (float)(T)(code[byte >> 4] * am);
                const float w_lo = (float)(T)(code[byte & 0x0Fu] * am);
                // Explicit fma: -fno-fast-math disables contraction, but a deliberate fused
                // multiply-add is both allowed and more accurate than mul-then-add.
                acc_hi = fma((float)A[k], w_hi, acc_hi);
                acc_lo = fma((float)A[k + 1], w_lo, acc_lo);
            }
            const float word_sum = acc_hi + acc_lo;
            if (w == 0) {
                acc0 += word_sum;
            } else if (w == 1) {
                acc1 += word_sum;
            } else if (w == 2) {
                acc2 += word_sum;
            } else {
                acc3 += word_sum;
            }
        }
    }

    const float total = simd_sum((acc0 + acc1) + (acc2 + acc3));
    if (lane == 0) {
        out[n] = (T)total;
    }
}

#define BNB_GEMV_4BIT_KERNEL(NAME, T)                                                                                \
    kernel void NAME(                                                                                                \
        device const float* code [[buffer(0)]],    /* 16-entry 4-bit code (NF4 or FP4) */                           \
        device const uchar* B [[buffer(1)]],       /* packed nibbles, N*K/2 bytes, row-major [N, K] */              \
        device const float* absmax [[buffer(2)]],  /* per-block scales over the flattened [N*K] index */            \
        device const T* A [[buffer(3)]],           /* activations, K elements of T */                               \
        device T* out [[buffer(4)]],               /* N elements of T */                                            \
        constant uint& K [[buffer(5)]],                                                                              \
        constant uint& bs_shift [[buffer(6)]], /* log2(blocksize) */                                                 \
        uint n [[threadgroup_position_in_grid]],                                                                     \
        uint lane [[thread_index_in_simdgroup]]) {                                                                   \
        gemv_4bit_body<T>(code, B, absmax, A, out, K, bs_shift, n, lane);                                            \
    }

BNB_GEMV_4BIT_KERNEL(gemv_4bit_fp32, float)
BNB_GEMV_4BIT_KERNEL(gemv_4bit_fp16, half)
BNB_GEMV_4BIT_KERNEL(gemv_4bit_bf16, bfloat)

// ---- Phase M3: chunked 4-bit dequant into the ACTIVATION dtype (gemm_4bit scratch) ----
// Fills the scratch B_dq consumed by MPSMatrixMultiplication in bnb_mps_gemm_4bit. One
// thread per 32-element chunk (16 packed bytes, one uint4 load), writing
// (T)(code[nib] * absmax) -- the same rounding as the reference's B_dq.to(dtype), so the
// GEMM multiplies exactly the weights the oracle multiplies. Preconditions match the fused
// gemv kernel (enforced by the Python router): K % 32 == 0 so rows are 16-byte aligned and
// total elements are a multiple of 32; blocksize is a power of two >= 32 (bs_shift =
// log2(blocksize)), so a chunk never straddles an absmax block.
template <typename T>
static inline void dequantize_4bit_chunked_body(
    device const float* code,
    device const uchar* B,
    device const float* absmax,
    device T* out,
    uint bs_shift,
    uint chunk) {
    const ulong base = (ulong)chunk << 5;  // first element index of this chunk
    device const uint4* p = (device const uint4*)(B + (base >> 1));
    const uint4 packed = *p;
    const float am = absmax[base >> bs_shift];

#pragma unroll
    for (uint w = 0; w < 4; ++w) {
        const uint word = packed[w];
        // Little-endian: byte b of `word` is packed byte (base/2 + w*4 + b), holding
        // elements base + w*8 + 2b (high nibble) and base + w*8 + 2b + 1 (low nibble).
#pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint byte = (word >> (b << 3)) & 0xFFu;
            const ulong j = base + (ulong)((w << 3) | (b << 1));
            out[j] = (T)(code[byte >> 4] * am);
            out[j + 1] = (T)(code[byte & 0x0Fu] * am);
        }
    }
}

#define BNB_DEQUANT_4BIT_CHUNKED_KERNEL(NAME, T)                                                                     \
    kernel void NAME(                                                                                                \
        device const float* code [[buffer(0)]],   /* 16-entry 4-bit code (NF4 or FP4) */                            \
        device const uchar* B [[buffer(1)]],      /* packed nibbles, row-major [N, K], N*K/2 bytes */               \
        device const float* absmax [[buffer(2)]], /* per-block scales over the flattened [N*K] index */             \
        device T* out [[buffer(3)]],              /* N*K elements of T (the GEMM scratch) */                        \
        constant uint& bs_shift [[buffer(4)]],    /* log2(blocksize) */                                             \
        uint chunk [[thread_position_in_grid]]) {                                                                   \
        dequantize_4bit_chunked_body<T>(code, B, absmax, out, bs_shift, chunk);                                      \
    }

BNB_DEQUANT_4BIT_CHUNKED_KERNEL(dequantize_4bit_chunked_fp32, float)
BNB_DEQUANT_4BIT_CHUNKED_KERNEL(dequantize_4bit_chunked_fp16, half)
BNB_DEQUANT_4BIT_CHUNKED_KERNEL(dequantize_4bit_chunked_bf16, bfloat)

// ---- Phase M3: bias epilogue for gemm_4bit ----
// out[m, n] += bias[n], broadcast over rows, in the activation dtype (reproducing
// F.linear's bias add on the T-typed matmul result). 2-D grid: x = n (column), y = m (row).
#define BNB_GEMM_BIAS_ADD_KERNEL(NAME, T)                                                                            \
    kernel void NAME(                                                                                                \
        device T* out [[buffer(0)]],           /* [M, N] row-major */                                               \
        device const T* bias [[buffer(1)]],    /* [N] */                                                            \
        constant uint& N [[buffer(2)]],                                                                              \
        uint2 gid [[thread_position_in_grid]]) {                                                                     \
        const ulong idx = (ulong)gid.y * (ulong)N + (ulong)gid.x;                                                    \
        out[idx] = (T)(out[idx] + bias[gid.x]);                                                                      \
    }

BNB_GEMM_BIAS_ADD_KERNEL(gemm_bias_add_fp32, float)
BNB_GEMM_BIAS_ADD_KERNEL(gemm_bias_add_fp16, half)
BNB_GEMM_BIAS_ADD_KERNEL(gemm_bias_add_bf16, bfloat)

// ---- Phase O2: fused 8-bit blockwise optimizer update (adam, lion) ----
// One threadgroup per 256-element state block (blocksize is fixed at 256 by the op
// contract). Each thread owns one element: it dequantizes the block's optimizer state via
// qmap + per-block absmax (the dequantize_blockwise math above), applies the optimizer
// update in fp32 (matching backends/default/ops.py::_optimizer_update_8bit_blockwise_default,
// the O1 oracle: decoupled weight decay for adam/lion, adam bias corrections precomputed on
// the host in double and passed as fp32 -- exactly the scalars torch's kernels see), then
// requantizes the updated state in place: a simd_max + threadgroup reduction produces the
// NEW per-block absmax, and each value is bucketed into the 256-entry qmap with the same
// midpoint binary search as quantize_blockwise (including the full-block reciprocal-multiply
// vs tail-block direct-divide asymmetry). Built -fno-fast-math like everything else, so the
// fp32 arithmetic tracks the oracle to ulps.

// Must match the host's BnbOptParams field-for-field (csrc/mps_ops.mm). n is 64-bit so a state
// tensor may exceed 2^32 elements; the rest are 4-byte, 16 of them, so the struct is 72 bytes
// with no padding on either side.
struct OptParams {
    ulong n;
    uint optimizer_id;      // cpu/triton ids: 0 momentum, 1 rmsprop, 2 adagrad, 3 adam, 4 lion, 5 ademamix
    uint first_step;        // momentum: 1 on step 1 (state = grad), else 0
    float beta1;
    float one_minus_beta1;  // host-computed in double, rounded to fp32 (matches torch scalars)
    float beta2;
    float one_minus_beta2;
    float beta3;            // ademamix
    float one_minus_beta3;  // ademamix
    float alpha;            // ademamix
    float eps;
    float correction1;    // ademamix: 1 - beta1^step
    float correction2;    // adam/ademamix: sqrt(1 - beta2^step)
    float update_scale;   // adam: -lr / (1 - beta1^step); everything else: -lr
    float wd_factor;      // decoupled (adam/lion/ademamix): 1 - lr*wd, exactly 1.0 when wd == 0
    float weight_decay;   // coupled (momentum/rmsprop/adagrad): grad += wd * p
    float gnorm_scale;
};
static_assert(sizeof(OptParams) == 72, "OptParams layout must match the host's BnbOptParams");

constexpr constant uint OPT_MOMENTUM = 0u;
constexpr constant uint OPT_RMSPROP = 1u;
constexpr constant uint OPT_ADAGRAD = 2u;
constexpr constant uint OPT_ADAM = 3u;
constexpr constant uint OPT_LION = 4u;
constexpr constant uint OPT_ADEMAMIX = 5u;

// Requantize one 256-element state block in place: new per-block absmax via reduction, then
// bucket each value into the qmap. `scratch` must hold one float per simdgroup. The leading
// device-scope barrier guarantees every thread's dequant READ of the old absmax/codes has
// completed before the new values are written (threads in other simdgroups may otherwise
// still be reading when tid 0 writes), and doubles as the reuse fence for `scratch`.
static inline void requantize_state_block(
    float value,
    bool valid,
    bool is_tail,
    device const float* qmap,
    device uchar* codes,  // already offset to this block's first element
    device float* absmax_out,
    uint i,  // element index within the block (== tid)
    uint block_id,
    uint tid,
    uint simd_lane,
    uint simd_group,
    uint n_simdgroups,
    threadgroup float* scratch) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float sm = simd_max(valid ? fabs(value) : 0.0f);
    if (simd_lane == 0) {
        scratch[simd_group] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    for (uint i = 0; i < n_simdgroups; ++i) {
        amax = fmax(amax, scratch[i]);
    }

    // Same full/tail asymmetry as quantize_blockwise (see the header comment at the top).
    const float stored = is_tail ? fmax(amax, 1e-38f) : amax;
    if (tid == 0) {
        absmax_out[block_id] = stored;
    }
    if (!valid) {
        return;
    }

    const float inv = 1.0f / fmax(amax, 1e-38f);
    const float scaled = clamp(is_tail ? (value / stored) : (value * inv), -1.0f, 1.0f);
    uint lo = 0;
    uint hi = 255;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const float bound = (qmap[mid] + qmap[mid + 1]) * 0.5f;
        if (bound < scaled) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    codes[i] = (uchar)lo;
}

// OP is a template parameter, not a runtime switch: each (optimizer, dtype) pair gets its own
// specialized kernel containing only its own update. A single kernel with all six paths made the
// compiler budget registers for the largest (ademamix's three states) and cost adam ~18% and lion
// ~26% versus their Phase-O2 kernels (measured A/B, flat clone() control).
template <typename T, uint OP>
static inline void optimizer_update_8bit_blockwise_body(
    device const T* g,
    device T* p,
    device uchar* state1,
    device uchar* state2,
    device const float* qmap1,
    device const float* qmap2,
    device float* absmax1,
    device float* absmax2,
    constant OptParams& prm,
    uint block_id,
    uint tid,
    uint simd_lane,
    uint simd_group,
    uint n_simdgroups,
    threadgroup float* scratch) {
    // The block's base offset is 64-bit (a state tensor may exceed 2^32 elements); everything
    // per-element indexes block-local in 32 bits off pointers offset once here. Apple GPUs have
    // no native 64-bit integer ALU, so a ulong per-element index costs every load and store
    // (measured: adam ~18%, lion ~24% slower) -- the same lesson as the per-block quant kernels.
    // The dispatcher launches ceil(n/256) blocks, so start < n always holds.
    const ulong start = (ulong)block_id * 256ul;
    const uint len = (uint)min(256ul, prm.n - start);
    const bool valid = tid < len;
    const bool is_tail = len < 256u;
    constexpr uint op = OP;  // compile-time: dead branches are removed, barriers stay uniform
    constexpr bool has_state2 = op == OPT_ADAM || op == OPT_ADEMAMIX;
    constexpr bool is_ademamix = op == OPT_ADEMAMIX;
    // ademamix stacks state1 as [m1, m2]: codes [2, n], absmax [2, blocks].
    const ulong blocks = (prm.n + 255ul) / 256ul;
    device const T* gb = g + start;
    device T* pb = p + start;
    device uchar* c1 = state1 + start;
    device uchar* c1b = is_ademamix ? state1 + prm.n + start : c1;  // ademamix m2; in-bounds otherwise
    device uchar* c2 = state2 + start;

    // Dequantize state + load grad/param in fp32 (grad = g * gnorm_scale, like the oracle).
    float grad = 0.0f;
    float pv = 0.0f;
    float s1 = 0.0f;
    float s1b = 0.0f;  // ademamix m2
    float s2 = 0.0f;
    if (valid) {
        grad = (float)gb[tid] * prm.gnorm_scale;
        pv = (float)pb[tid];
        s1 = qmap1[c1[tid]] * absmax1[block_id];
        if (is_ademamix) {
            s1b = qmap1[c1b[tid]] * absmax1[blocks + block_id];
        }
        if (has_state2) {
            s2 = qmap2[c2[tid]] * absmax2[block_id];
        }
    }

    // Each branch follows the operation order of backends/cpu/ops.py (the parity oracle).
    if constexpr (op == OPT_ADAM) {
        // m = m*beta1 + (1-beta1)*grad; v = v*beta2 + (1-beta2)*grad^2
        s1 = s1 * prm.beta1 + prm.one_minus_beta1 * grad;
        s2 = s2 * prm.beta2 + prm.one_minus_beta2 * (grad * grad);
        // p = p*(1 - lr*wd) - lr/correction1 * m / (sqrt(v)/correction2 + eps)
        const float denom = sqrt(s2) / prm.correction2 + prm.eps;
        pv = pv * prm.wd_factor;
        pv = pv + prm.update_scale * (s1 / denom);
    } else if constexpr (op == OPT_LION) {
        // p = p*(1 - lr*wd) - lr * sign(m*beta1 + (1-beta1)*grad); m = m*beta2 + (1-beta2)*grad
        pv = pv * prm.wd_factor;
        const float u = s1 * prm.beta1 + prm.one_minus_beta1 * grad;
        pv = pv + prm.update_scale * sign(u);
        s1 = s1 * prm.beta2 + prm.one_minus_beta2 * grad;
    } else if constexpr (op == OPT_ADEMAMIX) {
        // m1 = m1*beta1 + (1-beta1)*g; m2 = m2*beta3 + (1-beta3)*g; nu = nu*beta2 + (1-beta2)*g^2
        s1 = s1 * prm.beta1 + prm.one_minus_beta1 * grad;
        s1b = s1b * prm.beta3 + prm.one_minus_beta3 * grad;
        s2 = s2 * prm.beta2 + prm.one_minus_beta2 * (grad * grad);
        // p = p*(1 - lr*wd) - lr * (m1/c1 + alpha*m2) / (sqrt(nu)/c2 + eps)
        const float update = (s1 / prm.correction1 + prm.alpha * s1b) / (sqrt(s2) / prm.correction2 + prm.eps);
        pv = pv * prm.wd_factor;
        pv = pv + prm.update_scale * update;
    } else {
        // Coupled weight decay for momentum / rmsprop / adagrad: grad += wd * p.
        grad = grad + prm.weight_decay * pv;
        if constexpr (op == OPT_MOMENTUM) {
            // step 1: m = grad; else m = m*beta1 + grad. p = p - lr*m
            s1 = prm.first_step ? grad : s1 * prm.beta1 + grad;
            pv = pv + prm.update_scale * s1;
        } else if constexpr (op == OPT_RMSPROP) {
            // s = s*beta1 + (1-beta1)*grad^2; p = p - lr * grad / (sqrt(s) + eps)
            s1 = s1 * prm.beta1 + prm.one_minus_beta1 * (grad * grad);
            pv = pv + prm.update_scale * (grad / (sqrt(s1) + prm.eps));
        } else if constexpr (op == OPT_ADAGRAD) {
            // s = s + grad^2; p = p - lr * grad / (sqrt(s) + eps)
            s1 = s1 + grad * grad;
            pv = pv + prm.update_scale * (grad / (sqrt(s1) + prm.eps));
        }
    }

    if (valid) {
        pb[tid] = (T)pv;
    }

    requantize_state_block(
        s1, valid, is_tail, qmap1, c1, absmax1, tid, block_id, tid, simd_lane, simd_group, n_simdgroups, scratch
    );
    if constexpr (is_ademamix) {
        requantize_state_block(
            s1b, valid, is_tail, qmap1, c1b, absmax1 + blocks, tid, block_id, tid, simd_lane, simd_group,
            n_simdgroups, scratch
        );
    }
    if constexpr (has_state2) {
        requantize_state_block(
            s2, valid, is_tail, qmap2, c2, absmax2, tid, block_id, tid, simd_lane, simd_group, n_simdgroups,
            scratch
        );
    }
}

// For 1-state optimizers (momentum/rmsprop/adagrad/lion) the dispatcher binds the state1/qmap1/
// absmax1 buffers to the state2 slots as placeholders; they are never dereferenced (has_state2 is
// false).
#define BNB_OPTIMIZER_UPDATE_8BIT_KERNEL(NAME, T, OP)                                                                     \
    kernel void NAME(                                                                                                \
        device const T* g [[buffer(0)]],                                                                             \
        device T* p [[buffer(1)]],                                                                                   \
        device uchar* state1 [[buffer(2)]],                                                                          \
        device uchar* state2 [[buffer(3)]],                                                                          \
        device const float* qmap1 [[buffer(4)]],  /* 256-entry signed dynamic map */                                 \
        device const float* qmap2 [[buffer(5)]],  /* 256-entry unsigned dynamic map */                               \
        device float* absmax1 [[buffer(6)]],                                                                         \
        device float* absmax2 [[buffer(7)]],                                                                         \
        constant OptParams& prm [[buffer(8)]],                                                                       \
        uint block_id [[threadgroup_position_in_grid]],                                                              \
        uint tid [[thread_position_in_threadgroup]],                                                                 \
        uint simd_lane [[thread_index_in_simdgroup]],                                                                \
        uint simd_group [[simdgroup_index_in_threadgroup]],                                                          \
        uint n_simdgroups [[simdgroups_per_threadgroup]]) {                                                          \
        threadgroup float scratch[32];                                                                               \
        optimizer_update_8bit_blockwise_body<T, OP>(                                                                     \
            g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, prm, block_id, tid, simd_lane, simd_group,          \
            n_simdgroups, scratch                                                                                    \
        );                                                                                                           \
    }

// One specialized kernel per (optimizer, dtype); the host picks by name.
#define BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(OPNAME, OP)                                                                 \
    BNB_OPTIMIZER_UPDATE_8BIT_KERNEL(optimizer_update_8bit_blockwise_##OPNAME##_fp32, float, OP)                      \
    BNB_OPTIMIZER_UPDATE_8BIT_KERNEL(optimizer_update_8bit_blockwise_##OPNAME##_fp16, half, OP)                       \
    BNB_OPTIMIZER_UPDATE_8BIT_KERNEL(optimizer_update_8bit_blockwise_##OPNAME##_bf16, bfloat, OP)

BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(momentum, OPT_MOMENTUM)
BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(rmsprop, OPT_RMSPROP)
BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(adagrad, OPT_ADAGRAD)
BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(adam, OPT_ADAM)
BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(lion, OPT_LION)
BNB_OPTIMIZER_UPDATE_8BIT_KERNELS(ademamix, OPT_ADEMAMIX)

// ---- 4-bit blockwise quantize (NF4/FP4): A (float32) -> packed out + absmax ----
// `bounds` are the 15 midpoints of the SORTED 16-entry code; `order` maps the searchsorted
// index back to the stored 4-bit index (identity for NF4, the argsort remap for FP4).
// blocksize is even, so element pairs never cross block boundaries: each block packs its own
// bytes at output offset (start / 2), padding a final odd element's low nibble with 0 (as the
// reference does at the end of the whole array).
kernel void quantize_4bit(
    device const float* bounds [[buffer(0)]],  // 15 ascending midpoints
    device const uchar* order [[buffer(1)]],   // 16-entry remap
    device const float* A [[buffer(2)]],
    device uchar* out [[buffer(3)]],
    device float* absmax [[buffer(4)]],
    constant ulong& n [[buffer(5)]],
    constant uint& blocksize [[buffer(6)]],
    uint block_id [[thread_position_in_grid]]
) {
    // 64-bit base offset so n may exceed 2^32; per-element loops below stay block-local uint.
    const ulong start = (ulong)block_id * (ulong)blocksize;
    if (start >= n) {
        return;
    }
    const uint len = (uint)min((ulong)blocksize, n - start);
    const bool is_tail = len < blocksize;
    device const float* Ab = A + start;

    float amax = 0.0f;
    for (uint i = 0; i < len; ++i) {
        amax = fmax(amax, fabs(Ab[i]));
    }
    const float stored = is_tail ? fmax(amax, 1e-38f) : amax;
    absmax[block_id] = stored;
    const float inv = 1.0f / fmax(amax, 1e-38f);

    const uint nbytes = (len + 1u) >> 1;
    device uchar* outb = out + (start >> 1);
    for (uint k = 0; k < nbytes; ++k) {
        const uint hi_idx = 2u * k;
        const uint lo_idx = hi_idx + 1u;

        const float hs = clamp(is_tail ? (Ab[hi_idx] / stored) : (Ab[hi_idx] * inv), -1.0f, 1.0f);
        const uchar hi = order[searchsorted_left(hs, bounds, 15)];

        // For an odd-length tail block the final low nibble is padding: the reference pads
        // `scaled` with 0.0 and quantizes THAT (not a literal 0), so match it.
        const float ls = (lo_idx < len) ? clamp(is_tail ? (Ab[lo_idx] / stored) : (Ab[lo_idx] * inv), -1.0f, 1.0f) : 0.0f;
        const uchar lo = order[searchsorted_left(ls, bounds, 15)];
        outb[k] = (uchar)((hi << 4) | lo);
    }
}

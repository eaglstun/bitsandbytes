# Native vs the Hub kernel vs pure torch: measurements and the routing change (2026-12-12)

_Part of the Apple Silicon engineering record — index in [`MPS_STATUS.md`](../MPS_STATUS.md#engineering-record)._

> **Historical record.** This describes the backend as it was when the phase landed. For what is
> true now, see [`MPS_STATUS.md`](../MPS_STATUS.md).

Measured on an M4 Max, macOS 27.2.1, torch 2.13.0, with the `kernels` package installed, so the
Hugging Face Hub kernel (`kernels-community/bitsandbytes-mps`) loads. The July audit
([00-phase1-audit](00-phase1-audit.md)) recorded that the Hub kernel never ran on the audit
machine. That was true then and stopped being true once `kernels` was installed, but nobody had
compared it against native since.

## How it started

Every `bitsandbytes::` op now has an `mps` or `default` kernel (a dispatcher scan of all 20), so
the remaining gaps are speed, not crashes. A batch-1 timing of LLM.int8() against `Linear4bit`
showed both quantized layers flat at ~0.85 ms across batch sizes, the signature of fixed per-call
overhead, and `Linear4bit` far above the fused GEMV's recorded ~0.29 ms.

## Double quant costs a second native call

| batch-1 forward, 4096×4096 fp16 | time | `torch.mps.synchronize()` per forward |
| --- | --- | --- |
| raw `gemv_4bit` op | 0.152 ms | |
| `Linear4bit`, `compress_statistics=False` | 0.243 ms | 1 |
| `Linear4bit`, `compress_statistics=True` (default) | 0.605 ms | 2 |

The nested absmax (262,144 values for this layer, `numel / 64`) is decoded with a separate
`dequantize_blockwise` call, which pays its own cross-queue sync. A first prototype of routing that
decode to torch used a 65,536-element threshold on the mistaken belief that the tensor held ~1,024
values (that is the second-level block count, 262,144 / 256). It never triggered, and its "result"
was noise; rerun with the path confirmed in use, it cut 22–28% in the prototype, **11–17%** in a
careful in-process A/B of the final change.

## Native vs pure torch vs the Hub kernel

Per-block ops, median ms over alternating processes (eager = dynamo disabled, i.e. what runs if
`torch.compile` hits its recompile limit):

| op | numel | native | compiled torch | eager torch |
| --- | --- | --- | --- | --- |
| `quantize_blockwise` | 2^18 | 0.577 | 0.208 | 1.456 |
| | 2^22 | 0.355 | 0.752 | 5.079 |
| | 2^24 | 0.805 | 2.564 | 21.333 |
| `dequantize_blockwise` | 2^18 | 0.189 | 0.043 | 0.067 |
| | 2^22 | 0.215 | 0.053 | 0.379 |
| | 2^24 | 0.463 | 0.170 | 1.462 |
| `quantize_4bit` (nf4) | 2^18 | 0.311 | 0.058* | 0.037* |
| | 2^24 | 0.635 | 0.244* | 0.244* |
| `dequantize_4bit` (nf4) | 2^18 | 0.289 | 0.037* | 0.030* |
| | 2^24 | 0.718 | 0.462* | 0.482* |

\* With native disabled, the 4-bit ops fall to the **Hub kernel**, not pure torch, which is why
"compiled" and "eager" match there. The first reading of this table took that column for pure torch.

`dequantize_blockwise` crossover against **eager** torch: eager 0.220 vs native 0.288 ms at 2^21,
0.473 vs 0.313 at 2^22. Hence the 2^21 threshold: below it torch wins even uncompiled.

Batch-1 `Linear4bit` (fp16, `compress_statistics=False`, 8 alternating runs, a spy confirming
which kernel ran):

| shape (N×K) | native | Hub |
| --- | --- | --- |
| 4096×4096 | 0.34–0.43 ms | 0.11–0.12 ms |
| 11008×4096 | 0.58–0.67 ms | 0.15–0.23 ms |
| 4096×11008 | 0.64–0.71 ms | 0.18–0.25 ms |

**Why native loses at batch 1:** the dylib links no libtorch (a deliberate choice, so it is
independent of the torch ABI), so it cannot submit onto torch's MPS stream. Each call synchronizes
torch's queue and then blocks on its own ([05-sync-and-offsets](05-sync-and-offsets.md) measured
~0.15 ms). The Hub kernel is a torch extension and runs on torch's stream with no sync. At batch 1
its whole call is cheaper than the native sync alone.

## Is the Hub kernel exact?

Against the cpu reference, on 256×512 randn and on partial-block shapes:

- **`dequantize_4bit`**: bit-exact, NF4 and FP4, all dtypes.
- **`quantize_4bit` NF4**: bit-exact, except the padding nibble of an **odd** element count. The
  reference quantizes the padding value 0.0 (NF4 code 7); the Hub kernel writes a literal 0 nibble.
  No value changes, but the packed bytes do, so odd counts do not route to the Hub kernel.
- **`quantize_4bit` FP4: wrong.** 6,492–10,642 of 65,536 bytes differ (block sizes 512–64). On
  all 10,373 differing elements of one run the Hub result is farther from the true value (none
  closer). The pattern: values that belong at **±0.6667 are rounded to ±0.5**, a misplaced
  boundary between those two levels. Mean reconstruction error 0.097 → 0.119 (+23%), max 0.61 →
  0.96. (727 further differences are +0 vs −0 codes, harmless.) Upstream bitsandbytes uses this
  kernel on macOS 26+ with `kernels` installed.
- **`gemv_4bit`**: outside the documented parity tolerances in 4 of 6 quant-type/dtype
  combinations, by up to 2.37x the bf16 allowance (likely lower-precision accumulation). Native is
  within tolerance in all six, essentially exact in fp16/bf16 (fp32 accumulation).

## The change

Only bit-exact switches (see the routing table in [`MPS_STATUS.md`](../MPS_STATUS.md)):
`dequantize_4bit` → Hub first; `quantize_4bit` NF4 with an even count → Hub first; FP4 never the
Hub kernel (not even as the fallback it used to be); `dequantize_blockwise` ≤ 2^21 → pure torch;
`gemv_4bit` stays native.

End to end against `main`: NF4 quantize of an 11008×4096 weight **1.94 → 0.62 ms**; `Linear4bit`
forwards with the default double quant **11–17% faster** (in-process A/B toggling only the
threshold; the cross-process A/B was too noisy to resolve the batch-1 cases).

**Tests.** `TestNativeMetalPath` now forces native routing (Hub off, threshold off), since
otherwise the native kernels would silently go untested on any machine with `kernels`. A new
`TestRouting` pins every rule with spies and bit-exactness checks; its FP4 case is the regression
test for the Hub bug. Each rule was sabotaged in turn and caught. Parity: 407 passed, the 26
known failures.

## Not done

- **Using the Hub GEMV anyway** (3x at batch 1) would mean accepting its precision: a deliberate
  tolerance decision, not a routing fix.
- **Removing the sync tax** means building against libtorch to use its stream, giving up the
  dylib's independence from the torch ABI. It is the only way native can win at batch 1.
- **Tuning the per-block kernels** (per-element parallelism) helps large tensors and Macs without
  the Hub kernel, but cannot beat the Hub kernel while the sync remains.

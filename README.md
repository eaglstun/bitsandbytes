<p align="center"><img src="https://avatars.githubusercontent.com/u/175231607?s=200&v=4" alt=""></p>
<h1 align="center">bitsandbytes</h1>
<p align="center">
    <a href="https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/bitsandbytes-foundation/bitsandbytes.svg?color=blue"></a>
    <a href="https://pepy.tech/project/bitsandbytes"><img alt="Downloads" src="https://static.pepy.tech/badge/bitsandbytes/month"></a>
    <a href="https://github.com/bitsandbytes-foundation/bitsandbytes/actions/workflows/tests-nightly.yml"><img alt="Nightly Unit Tests" src="https://img.shields.io/github/actions/workflow/status/bitsandbytes-foundation/bitsandbytes/tests-nightly.yml?logo=github&label=Nightly%20Tests"></a>
    <a href="https://github.com/bitsandbytes-foundation/bitsandbytes/releases"><img alt="GitHub Release" src="https://img.shields.io/github/v/release/bitsandbytes-foundation/bitsandbytes"></a>
    <a href="https://pypi.org/project/bitsandbytes/"><img alt="PyPI - Python Version" src="https://img.shields.io/pypi/pyversions/bitsandbytes"></a>
</p>

> [!IMPORTANT]
> **This is a fork of [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) that adds a native Metal backend for Apple Silicon.** Everything else tracks upstream `main` (currently 0.51.0). `pip install bitsandbytes` installs upstream, not this fork. See [Why this fork exists](#why-this-fork-exists).

## Why this fork exists

Upstream bitsandbytes has no compiled kernels for Apple Silicon GPUs. On the `mps` device it tries an optional prebuilt kernel downloaded from the Hugging Face Hub (macOS 26+ with the `kernels` package installed); otherwise every op runs as plain PyTorch. That works, but 4-bit inference and QLoRA training on a Mac pay for it.

This fork adds hand-written Metal kernels, compiled into the package as `libbitsandbytes_mps.dylib` + `bitsandbytes.metallib`:

| Operation on `mps` | This fork | Measured |
| --- | --- | --- |
| 4-bit (NF4/FP4) and 8-bit blockwise quantize / dequantize | native Metal | bit-exact against the CPU reference |
| `gemv_4bit` (batch-1 inference) | native, fused dequant + dot product | 3.4–6.2x vs dequantize + `F.linear` |
| `gemm_4bit` (batched), fp32 / fp16 / bf16 | native (`MPSMatrixMultiplication`; MPSGraph for bf16) | fp16: ~2.5x at small batch, ~parity at large batch, where the GEMM itself dominates. bf16: 0.98–2.11x at CogView4-6B training shapes |
| `gemm_4bit_backward` (QLoRA backward) | native, fused | −12.8% backward time in the training run below |

End to end, turning on the native bf16 GEMM and fused backward makes a CogView4-6B QLoRA training step (512×512, batch 1, M4 Max) **15.3% faster** than with both switched off and replaced by dequantize + `F.linear`: 9.39 s → 7.96 s, n=6 per arm, arm order alternated. Quantize/dequantize were native in both arms, so this is not a measurement against upstream.

If the native library is missing or fails its load-time check, every op falls back to the same pure-PyTorch path upstream uses, so nothing crashes. LLM.int8() runs through that pure-PyTorch path (slow). The 8-bit optimizers are not implemented on `mps` yet.

### Install from source (Apple Silicon)

```bash
git clone https://github.com/eaglstun/bitsandbytes.git && cd bitsandbytes
cmake -DCOMPUTE_BACKEND=mps -S . && make -j8      # builds the dylib + metallib in place
pip install -e . --no-build-isolation             # packaging does not re-run cmake: build first
python -c "from bitsandbytes.backends.mps import ops; print(ops._native_available())"  # True = Metal kernels active
```

Needs macOS 14+, an M1 or newer, PyTorch 2.6+ with MPS, CMake, and the Xcode command line tools (`xcrun metal`). Per-op status, test methodology and benchmark records: [`docs/apple_silicon/MPS_STATUS.md`](./docs/apple_silicon/MPS_STATUS.md).

---

`bitsandbytes` enables accessible large language models via k-bit quantization for PyTorch. We provide three main features for dramatically reducing memory consumption for inference and training:

- 8-bit optimizers uses block-wise quantization to maintain 32-bit performance at a small fraction of the memory cost.
- LLM.int8() or 8-bit quantization enables large language model inference with only half the required memory and without any performance degradation. This method is based on vector-wise quantization to quantize most features to 8-bits and separately treating outliers with 16-bit matrix multiplication.
- QLoRA or 4-bit quantization enables large language model training with several memory-saving techniques that don't compromise performance. This method quantizes a model to 4-bits and inserts a small set of trainable low-rank adaptation (LoRA) weights to allow training.

The library includes quantization primitives for 8-bit & 4-bit operations, through `bitsandbytes.nn.Linear8bitLt` and `bitsandbytes.nn.Linear4bit` and 8-bit optimizers through `bitsandbytes.optim` module.

## System Requirements

bitsandbytes has the following minimum requirements for all platforms:

- Python 3.10+
- [PyTorch](https://pytorch.org/get-started/locally/) 2.6+
  - _Note: While we aim to provide wide backwards compatibility, we recommend using the latest version of PyTorch for the best experience._

#### Accelerator support:

<small>Note: this table reflects the status of the current development branch. For the latest stable release, see the
[document in the 0.50.0 tag](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.50.0/README.md#accelerator-support).
</small>

##### Legend:
🚧 = Planned |
〰️ = Partially Supported |
✅ = Supported |
🐢 = Slow Implementation Supported |
❌ = Not Supported

<table>
  <thead>
    <tr>
      <th>Platform</th>
      <th>Accelerator</th>
      <th>Hardware Requirements</th>
      <th>LLM.int8()</th>
      <th>QLoRA 4-bit</th>
      <th>8-bit Optimizers</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6">🐧 <strong>Linux, glibc >= 2.24</strong></td>
    </tr>
    <tr>
      <td align="right">x86-64</td>
      <td>◻️ CPU</td>
      <td>Minimum: AVX2<br>Optimized: AVX512F, AVX512BF16</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟩 NVIDIA GPU <br><code>cuda</code></td>
      <td>SM60+ minimum<br>SM75+ recommended</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟥 AMD GPU <br><code>cuda</code></td>
      <td>
        CDNA: gfx908, gfx90a, gfx942, gfx950, gfx1250<br>
        RDNA: gfx101X, gfx103X, gfx110X, gfx115X, gfx120X
      </td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟦 Intel GPU <br><code>xpu</code></td>
      <td>
        Data Center GPU Max Series<br>
        Arc A-Series (Alchemist)<br>
        Arc B-Series (Battlemage)
      </td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟪 Intel Gaudi <br><code>hpu</code></td>
      <td>Gaudi2, Gaudi3</td>
      <td>✅</td>
      <td>〰️</td>
      <td>❌</td>
    </tr>
    <tr>
      <td align="right">aarch64</td>
      <td>◻️ CPU</td>
      <td></td>
      <td>✅ *</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟩 NVIDIA GPU <br><code>cuda</code></td>
      <td>SM75+</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td colspan="6">🪟 <strong>Windows 11 / Windows Server 2022+</strong></td>
    </tr>
    <tr>
      <td align="right">x86-64</td>
      <td>◻️ CPU</td>
      <td>AVX2</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟩 NVIDIA GPU <br><code>cuda</code></td>
      <td>SM60+ minimum<br>SM75+ recommended</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟥 AMD GPU <br><code>cuda</code></td>
      <td>
        CDNA: gfx908, gfx90a<br>
        RDNA: gfx101X, gfx103X, gfx110X, gfx115X, gfx120X
      </td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟦 Intel GPU <br><code>xpu</code></td>
      <td>
        Arc A-Series (Alchemist) <br>
        Arc B-Series (Battlemage)
      </td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td align="right">arm64</td>
      <td>◻️ CPU</td>
      <td></td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>🟩 NVIDIA GPU <br><code>cuda</code></td>
      <td>SM100, SM120, SM121</td>
      <td>✅</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td colspan="6">🍎 <strong>macOS 14+</strong></td>
    </tr>
    <tr>
      <td align="right">arm64</td>
      <td>◻️ CPU</td>
      <td>Apple M1+</td>
      <td>✅ *</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td></td>
      <td>⬜ Metal <br><code>mps</code></td>
      <td>Apple M1+</td>
      <td>✅ *</td>
      <td>✅ <sup>1</sup></td>
      <td>🚧</td>
    </tr>
  </tbody>
</table>
<sup>* While supported, these marked features may lack in performance optimizations.</sup>

<small><sup>1</sup> This fork only (upstream has no native Metal kernels). On <code>mps</code>, 4-bit
matmul runs on native Metal kernels: a fused gemv for inference (M=1), and a GEMM for batches in
fp32/fp16 (<code>MPSMatrixMultiplication</code>) and bf16 (MPSGraph), plus a fused backward for QLoRA.
Shapes the native path does not accept use a slower dequantize+matmul fallback, and large-batch GEMM
performs on par with dequantize+matmul. Details:
<a href="./docs/apple_silicon/MPS_STATUS.md">docs/apple_silicon/MPS_STATUS.md</a>.</small>

## :book: Documentation

- [Official Documentation](https://huggingface.co/docs/bitsandbytes/main)
- 🤗 [Transformers](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- 🤗 [Diffusers](https://huggingface.co/docs/diffusers/quantization/bitsandbytes)
- 🤗 [PEFT](https://huggingface.co/docs/peft/developer_guides/quantization#quantize-a-model)

## :heart: Sponsors

The continued maintenance and development of `bitsandbytes` is made possible thanks to the generous support of our sponsors. Their contributions help ensure that we can keep improving the project and delivering valuable updates to the community.

<kbd><a href="https://hf.co" target="_blank"><img width="100" src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" alt="Hugging Face"></a></kbd>

## License

`bitsandbytes` is MIT licensed.

## How to cite us

If you found this library useful, please consider citing our work:

### QLoRA

```bibtex
@article{dettmers2023qlora,
  title={Qlora: Efficient finetuning of quantized llms},
  author={Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  journal={arXiv preprint arXiv:2305.14314},
  year={2023}
}
```

### LLM.int8()

```bibtex
@article{dettmers2022llmint8,
  title={LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale},
  author={Dettmers, Tim and Lewis, Mike and Belkada, Younes and Zettlemoyer, Luke},
  journal={arXiv preprint arXiv:2208.07339},
  year={2022}
}
```

### 8-bit Optimizers

```bibtex
@article{dettmers2022optimizers,
  title={8-bit Optimizers via Block-wise Quantization},
  author={Dettmers, Tim and Lewis, Mike and Shleifer, Sam and Zettlemoyer, Luke},
  journal={9th International Conference on Learning Representations, ICLR},
  year={2022}
}
```

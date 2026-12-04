# Speed and Memory Benchmark: BF16 vs Packed 2-bit Gate/Up + LoRA

**Conclusion:** real 2-bit gate/up + LoRA gives practically the same outputs
as the pseudo-quantized q2 + LoRA we evaluate (KL 0.0009, identical greedy
generations), while using 35% less VRAM than BF16 (5.27 vs 8.05 GB) and
decoding 1.23× faster (48.0 vs 38.9 tok/s), with prefill speed unchanged
(single run, batch size 1, RTX 5080).

## Goal

Measure the inference memory and latency of the recovered model as it would
actually be deployed, rather than the fake-quantized BF16 model we use for
training and evaluation.

| Model | Description |
|---|---|
| BF16 | `Qwen/Qwen3-4B-Instruct-2507`, unchanged |
| BF16 + LoRA | BF16 plus the same unmerged LoRA, to isolate the cost of the LoRA path |
| q2 | `gate_proj` and `up_proj` stored as real packed 2-bit weights; all other layers BF16 |
| q2 + LoRA | q2 plus rank-64 LoRA adapters on `gate_proj` and `up_proj`, unmerged |

The speed benchmark uses random LoRA weights with the same shapes as the real
adapters, since values don't affect speed or memory. The accuracy check
(`benchmarks/accuracy_check.py`) uses the trained OpenHermes adapter
(`ckpts/qwen3_4b_q2_gate_up_g32_openhermes/_latest`).

## Format (matches the recovery code)

The quantization is the same as `src/gate_up_quantization.py`:

- 2-bit codes `q ∈ {0,1,2,3}`, asymmetric: `w = q · scale + min`
- One `scale` and one `min` per group of 32 consecutive input weights
- Only `gate_proj` and `up_proj` (36 layers × 2 = 72 matrices of 9728 × 2560)

Storage per matrix:

| Tensor | Shape | Dtype | Size |
|---|---|---|---:|
| Packed codes (16 codes per int32, along K) | 160 × 9728 | int32 | 6.2 MB |
| Scales | 80 × 9728 | bf16 | 1.6 MB |
| Mins | 80 × 9728 | bf16 | 1.6 MB |
| Total (vs 49.8 MB in BF16) | | | 9.3 MB |

That works out to 3 bits per weight: 2 for the code plus 1 for the BF16 scale
and min, which are shared by 32 weights.

LoRA matches `src/adapters.py`: rank 64, alpha 64 (scale 1.0), on `gate_proj`
and `up_proj`, kept as a separate path rather than merged:
`y = dequant(W)·x + (alpha/rank)·B·(A·x)`. Merging would turn the 2-bit weights
back into BF16.

## Expected sizes

| Component | BF16 | q2 | q2 + LoRA |
|---|---:|---:|---:|
| Gate/up weights (1.79B params) | 3.59 GB | 0.67 GB | 0.67 GB |
| Everything else (embeddings, attention, `down_proj`, norms) | 4.46 GB | 4.46 GB | 4.46 GB |
| LoRA (56.6M params) | – | – | 0.11 GB |
| Total weights | ~8.05 GB | ~5.13 GB | ~5.24 GB |

## Kernel

A custom Triton kernel (`src/packed_2bit.py`). No new packages are needed:
Triton 3.8 is already in the `test` env.

- One fused kernel: each tile loads packed int32 codes and the group's
  scale and min, unpacks to BF16 in registers and runs `tl.dot` against the
  activation tile, accumulating in FP32. A full BF16 copy of the weight is
  never created.
- The same kernel handles both decode (M = batch size, padded to 16 rows
  for `tl.dot`) and prefill (M = batch × prompt length). The block sizes are
  autotuned separately for small and large M.
- LoRA runs as two small BF16 matmuls (`A·x`, then `B·(·)`) added to the
  output.

## Steps

1. **Kernel and layer:** `src/packed_2bit.py` with `pack_2bit(weight)`,
   the Triton matmul and a `Packed2BitLinear` module (with optional LoRA).
2. **Correctness:**
   - Compare the kernel's output against the existing fake-quant BF16
     reference (`src/gate_up_quantization.py`) on real layers, for several
     values of M. Differences should be at the level of BF16 rounding.
   - Run one short prompt end to end through q2 and check that the text
     is coherent, at the same level as the fake-quant q2.
3. **Benchmark script:** `benchmarks/speed_memory.py` builds each of the 3
   models in turn, from the same BF16 checkpoint, and measures:
   - **Memory:** weight memory on the GPU (`memory_allocated` after load) and
     peak memory during generation (`max_memory_allocated`)
   - **Prefill:** time to first token for 128, 512 and 2048 prompt tokens
   - **Decode:** tokens/s over 128 greedy tokens with the KV cache
   - **Kernel micro-benchmark:** one gate/up matmul, BF16 `F.linear` vs
     packed 2-bit, at M = 1, 16, 512 and 2048, to isolate the kernel from
     the Python overhead of `generate`
   - 3 warmup runs, then the median of 10 timed runs, synchronized with CUDA
     events. Batch size 1 by default.
4. **Report:** results go to `benchmarks/outputs/speed_memory/` (JSON), and a
   results table is added to this doc.

## Environment

- GPU: NVIDIA RTX 5080 (16 GB, Blackwell)
- Conda env `test`: torch 2.14.1, transformers 5.19.0, triton 3.8.0

## Caveats

- HF `generate` in eager mode has per-token Python overhead, which limits
  decode speed for both models. End-to-end speedups will therefore be
  smaller than the kernel micro-benchmark.
- Decode is memory-bound. With about 36% fewer weight bytes per token, the
  best case is roughly a 1.5× decode speedup, and only if the kernel reaches
  memory bandwidth similar to cuBLAS.
- Prefill is compute-bound: unpacking the weights adds work, so 2-bit
  prefill may be slower than BF16.
- The `down_proj` stays BF16, as in the recovery experiments.

## Results

### Accuracy (`benchmarks/accuracy_check.py`)

Teacher-forced next-token distributions on WikiText-2 test (16 × 512 tokens),
plus greedy generations on 4 chat prompts. "fake" is the BF16 fake-quant model
used in all experiments; "packed" is the real 2-bit model from this
benchmark. LoRA rows use the trained OpenHermes adapter.

| Model | Perplexity | KL vs BF16 | Top-1 agreement vs BF16 |
|---|---:|---:|---:|
| BF16 | 15.43 | 0 | 100% |
| BF16 + LoRA | 15.87 | 0.109 | 85.52% |
| q2 (fake) | 31.99 | 0.953 | 57.14% |
| q2 (packed) | 31.93 | 0.952 | 57.27% |
| q2 + LoRA (fake) | 19.89 | 0.401 | 72.73% |
| q2 + LoRA (packed) | 19.90 | 0.401 | 72.69% |

Packed directly against fake-quant:

| | KL | Top-1 agreement |
|---|---:|---:|
| q2 | 0.0021 | 97.59% |
| q2 + LoRA | 0.0009 | 98.26% |

- **The packed model is equivalent to the model we evaluate.** Its KL to
  the fake-quant model is about 450× smaller than the quantization damage
  (0.0021 vs 0.95), and perplexity matches within 0.1. The small difference
  comes from storing scale and min in BF16 instead of computing them in
  FP32. Greedy generations are identical for q2 + LoRA on all 4 prompts,
  and for q2 on 3 of 4.
- **LoRA recovery carries over to the packed model:** perplexity 31.9 → 19.9
  (BF16: 15.4), KL to BF16 0.95 → 0.40. q2 + LoRA answers the one-word
  question correctly ("Canberra"), where q2 rambles.
- **BF16 + LoRA** (an adapter trained for q2, applied to BF16) moves BF16
  only slightly (perplexity 15.4 → 15.9). It's a reference point, not a
  model anyone would deploy.

### Speed and memory (`benchmarks/speed_memory.py`)

Batch size 1, HF `generate` in eager mode, median of 10 runs after 3 warmup
runs. Prefill is one forward pass over a random-token prompt (time to first
token). Decode is measured over 128 greedy tokens from a 128-token prompt.
Peak memory is for a 2048-token prompt plus 128 new tokens. LoRA weights are
random, with the trained adapter's shapes (rank 64 on gate/up). Raw results:
`benchmarks/outputs/speed_memory/speed_memory_20261204_154406.json`.

| Model | VRAM after load (GB) | Peak VRAM (GB) | Prefill 128 (ms) | Prefill 512 (ms) | Prefill 2048 (ms) | Decode (ms/token) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 8.05 | 8.51 | 33.9 | 98.0 | 373.8 | 25.68 | 38.9 |
| BF16 + LoRA | 8.16 | 8.71 | 36.9 | 103.4 | 413.7 | 28.60 | 35.0 |
| Real q2 + LoRA | **5.27** | **5.78** | 36.7 | 104.7 | 408.8 | **20.82** | **48.0** |
| Real q2 (no LoRA, reference) | 5.14 | 5.60 | 33.8 | 99.1 | 377.2 | 15.21 | 65.8 |

Single gate/up matmul (9728 × 2560), median µs:

| M (tokens) | BF16 | q2 | q2 + LoRA |
|---:|---:|---:|---:|
| 1 | 71.7 | 20.5 (3.50×) | 31.7 (2.26×) |
| 4 | 69.7 | 45.1 (1.55×) | 67.6 (1.03×) |
| 16 | 69.5 | 22.5 (3.08×) | 35.8 (1.94×) |
| 512 | 249.9 | 262.1 (0.95×) | 296.5 (0.84×) |
| 2048 | 905.2 | 931.8 (0.97×) | 3437.7 (0.26×)\* |

\* Probably a measurement artifact: end to end, LoRA adds only about 0.4 ms
per layer at 2048 prompt tokens. To be re-run.

**Takeaways:**

- **Memory: −35%.** Weights drop from 8.05 GB to 5.27 GB (expected 5.24 GB),
  and peak memory from 8.51 GB to 5.78 GB.
- **Decode: 1.23× faster than BF16** (48.0 vs 38.9 tok/s). Decode is limited
  by reading the weights, and 2-bit gate/up cuts the bytes read per token.
- **Prefill: unchanged.** Real q2 + LoRA matches BF16 + LoRA, and q2 matches
  BF16. Prefill is compute-bound, and the fused kernel keeps up with cuBLAS.
- **LoRA uses up much of the decode gain.** Without LoRA, q2 reaches
  65.8 tok/s (1.69× BF16). The LoRA math itself is small (about 11 µs per
  matmul, about 0.8 ms per token), but decode slows by 5.6 ms/token. Most of
  the cost is per-operation launch overhead in eager mode, since the
  unmerged LoRA adds several small kernels per layer. BF16 + LoRA shows the
  same effect (−10% decode).
- **The small-batch (GEMV) kernel is slower at M=4 than the `tl.dot` kernel
  at M=16.** It only pays off at M=1, so batch sizes 2–4 should use the
  `tl.dot` kernel instead. This doesn't affect the batch-1 table above.

**Possible improvements:** fuse the LoRA path into fewer kernels, or capture
decode with CUDA graphs (`torch.compile` / static cache), to cut the launch
overhead and move q2 + LoRA decode toward the 65.8 tok/s of q2 alone.

**Caveat:** single benchmark run. The BF16 matmul reached about 700 GB/s
here, against about 380 GB/s while another training job shared the GPU, so
this run looks uncontended. It should still be repeated before the numbers
are reported.

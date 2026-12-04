"""Speed and memory: BF16 vs real packed 2-bit gate/up (with and without LoRA).

See docs/speed_memory_benchmark.md. Run from the repo root:

    python -m benchmarks.speed_memory
    python -m benchmarks.speed_memory --models bf16 q2_lora --prompt-lens 512 --runs 5
    python -m benchmarks.speed_memory --kernel-only
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.adapters import LoRALinear, add_lora_adapters
from src.packed_2bit import Packed2BitLinear, pack_gate_up

MODELS = ("bf16", "bf16_lora", "q2", "q2_lora")
GB = 1e9


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--decode-prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--kernel-m", type=int, nargs="+", default=[1, 4, 16, 512, 2048])
    parser.add_argument("--kernel-only", action="store_true", help="only run the single-layer kernel benchmark")
    parser.add_argument("--skip-kernel", action="store_true")
    parser.add_argument("--output-dir", default="benchmarks/outputs/speed_memory")
    return parser


def _sync_time(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _tensor_bytes(model: torch.nn.Module) -> dict[str, float]:
    gate_up = lora = other = 0
    for name, module in model.named_modules():
        for tensor_name, tensor in list(module.named_parameters(recurse=False)) + list(module.named_buffers(recurse=False)):
            size = tensor.numel() * tensor.element_size()
            if tensor_name in ("lora_a", "lora_b"):
                lora += size
            elif ".gate_proj" in f".{name}" or ".up_proj" in f".{name}":
                gate_up += size
            else:
                other += size
    return {"gate_up_gb": gate_up / GB, "lora_gb": lora / GB, "other_gb": other / GB, "total_gb": (gate_up + lora + other) / GB}


def load(kind: str, args, pad_token_id: int) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    if kind == "bf16_lora":
        # Same unmerged LoRA as src/adapters.py; random B (zeros by default) so the path does the same work.
        add_lora_adapters(model, SimpleNamespace(lora_targets=("gate_proj", "up_proj"), lora_rank=args.lora_rank, lora_alpha=args.lora_alpha))
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.lora_b.data.normal_(0, 1e-4)
    elif kind in ("q2", "q2_lora"):
        rank = args.lora_rank if kind == "q2_lora" else None
        pack_gate_up(model, args.group_size, lora_rank=rank, lora_alpha=args.lora_alpha)
    model.generation_config.pad_token_id = pad_token_id
    return model


@torch.inference_mode()
def bench_model(kind: str, args, tokenizer) -> dict:
    _free()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    model = load(kind, args, tokenizer.pad_token_id or tokenizer.eos_token_id)
    _free()
    result = {"model": kind, "weights_allocated_gb": (torch.cuda.memory_allocated() - baseline) / GB, **_tensor_bytes(model)}
    print(f"\n=== {kind}: {result['weights_allocated_gb']:.2f} GB allocated after load", flush=True)

    # Sanity check: the packed model should still produce coherent text.
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain gradient descent in two sentences."}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(chat, return_tensors="pt").to("cuda")
    sample = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    result["sample"] = tokenizer.decode(sample[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"sample: {result['sample']!r}", flush=True)

    vocab = model.config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(0)

    def ids(length: int) -> torch.Tensor:
        return torch.randint(0, vocab, (args.batch_size, length), device="cuda", generator=gen)

    # Prefill (time to first token): one forward over the prompt, building the KV cache.
    result["prefill"] = {}
    for length in args.prompt_lens:
        prompt = ids(length)
        times = _sync_time(lambda: model(prompt, use_cache=True, logits_to_keep=1), args.warmup, args.runs)
        median = statistics.median(times)
        result["prefill"][length] = {"ttft_ms": median * 1e3, "prefill_tok_per_s": args.batch_size * length / median, "times_s": times}
        print(f"prefill L={length:5d}: {median * 1e3:8.2f} ms", flush=True)

    # Decode: generate N tokens vs 1 token from the same prompt; the difference is N-1 decode steps.
    prompt = ids(args.decode_prompt_len)
    attention = torch.ones_like(prompt)

    def generate(n: int):
        return lambda: model.generate(input_ids=prompt, attention_mask=attention, max_new_tokens=n, min_new_tokens=n, do_sample=False)

    full = statistics.median(_sync_time(generate(args.new_tokens), args.warmup, args.runs))
    first = statistics.median(_sync_time(generate(1), args.warmup, args.runs))
    per_token = (full - first) / (args.new_tokens - 1)
    result["decode"] = {
        "prompt_len": args.decode_prompt_len,
        "new_tokens": args.new_tokens,
        "generate_total_ms": full * 1e3,
        "ms_per_token": per_token * 1e3,
        "tok_per_s": args.batch_size / per_token,
    }
    print(f"decode: {per_token * 1e3:.2f} ms/token, {args.batch_size / per_token:.1f} tok/s", flush=True)

    # Peak memory: longest prompt + full generation.
    _free()
    torch.cuda.reset_peak_memory_stats()
    longest = ids(max(args.prompt_lens))
    model.generate(input_ids=longest, attention_mask=torch.ones_like(longest), max_new_tokens=args.new_tokens,
                   min_new_tokens=args.new_tokens, do_sample=False)
    result["peak_gb"] = (torch.cuda.max_memory_allocated() - baseline) / GB
    result["peak_config"] = {"batch_size": args.batch_size, "prompt_len": max(args.prompt_lens), "new_tokens": args.new_tokens}
    print(f"peak memory: {result['peak_gb']:.2f} GB", flush=True)

    del model
    _free()
    return result


@torch.inference_mode()
def bench_kernel(args) -> list[dict]:
    """One Qwen3-4B gate/up matrix (9728 x 2560): BF16 F.linear vs packed 2-bit, with and without LoRA."""
    from triton.testing import do_bench

    n, k = 9728, 2560
    torch.manual_seed(0)
    linear = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
    packed = Packed2BitLinear.from_linear(linear, args.group_size)
    packed_lora = Packed2BitLinear.from_linear(linear, args.group_size)
    packed_lora.add_random_lora(args.lora_rank, args.lora_alpha)
    rows = []
    print("\n=== kernel: one 9728x2560 gate/up matmul", flush=True)
    for m in args.kernel_m:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        bf16 = do_bench(lambda: F.linear(x, linear.weight), return_mode="median") * 1e3
        q2 = do_bench(lambda: packed(x), return_mode="median") * 1e3
        q2_lora = do_bench(lambda: packed_lora(x), return_mode="median") * 1e3
        rows.append({"m": m, "bf16_us": bf16, "q2_us": q2, "q2_lora_us": q2_lora,
                     "q2_speedup": bf16 / q2, "q2_lora_speedup": bf16 / q2_lora})
        print(f"M={m:5d}  bf16 {bf16:8.1f} us  q2 {q2:8.1f} us ({bf16 / q2:.2f}x)  q2+LoRA {q2_lora:8.1f} us ({bf16 / q2_lora:.2f}x)", flush=True)
    return rows


def _table(results: list[dict], args) -> str:
    lines = [
        "| Model | Weights (GB) | Peak (GB) | " + " | ".join(f"TTFT {l} (ms)" for l in args.prompt_lens) + " | Decode (ms/tok) | Decode (tok/s) |",
        "|---|---:|---:|" + "---:|" * len(args.prompt_lens) + "---:|---:|",
    ]
    for r in results:
        ttft = " | ".join(f"{r['prefill'][l]['ttft_ms']:.1f}" for l in args.prompt_lens)
        lines.append(f"| {r['model']} | {r['weights_allocated_gb']:.2f} | {r['peak_gb']:.2f} | {ttft} | "
                     f"{r['decode']['ms_per_token']:.2f} | {r['decode']['tok_per_s']:.1f} |")
    return "\n".join(lines)


def main() -> None:
    args = _parser().parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "args": vars(args),
    }
    if not args.skip_kernel:
        report["kernel"] = bench_kernel(args)
    if not args.kernel_only:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        report["models"] = [bench_model(kind, args, tokenizer) for kind in args.models]
        print("\n" + _table(report["models"], args))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"speed_memory_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

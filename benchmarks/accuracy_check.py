"""Output accuracy of the real packed 2-bit model vs BF16 and vs the fake-quant model.

Compares next-token distributions on WikiText-2 (teacher-forced) and greedy
generations on a few chat prompts. Models:

    bf16            Qwen3-4B-Instruct-2507, unchanged
    bf16_lora       bf16 + the trained adapter (trained for q2, so only a reference point)
    fake_q2         gate/up fake-quantized in BF16 (src/gate_up_quantization.py; what the experiments use)
    packed_q2       gate/up real packed 2-bit (src/packed_2bit.py)
    fake_q2_lora    fake_q2 + trained adapter (src/adapters.py)
    packed_q2_lora  packed_q2 + the same trained adapter

Run from the repo root:
    python -m benchmarks.accuracy_check
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.adapters import add_lora_adapters
from src.gate_up_quantization import quantize_gate_up_projections
from src.packed_2bit import load_lora, pack_gate_up

PROMPTS = [
    "Explain gradient descent in two sentences.",
    "What is the capital of Australia? Answer in one word.",
    "Write a Python function that returns the n-th Fibonacci number.",
    'You have a tool get_weather(city: str). The user asks: "What is the weather in Paris?" '
    "Reply only with the JSON tool call.",
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-dir", default="ckpts/qwen3_4b_q2_gate_up_g32_openhermes/_latest")
    parser.add_argument("--num-seqs", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--output-dir", default="benchmarks/outputs/speed_memory")
    return parser


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _load(model_id: str):
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()


@torch.inference_mode()
def _logprobs(model, sequences: torch.Tensor) -> list[torch.Tensor]:
    """Per-sequence next-token log-probs [L, V], kept on CPU in fp16 to save memory."""
    out = []
    for seq in sequences:
        logits = model(seq[None].cuda()).logits[0].float()
        out.append(F.log_softmax(logits, dim=-1).half().cpu())
    return out


@torch.inference_mode()
def _generate(model, tokenizer, new_tokens: int) -> list[str]:
    texts = []
    for prompt in PROMPTS:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors="pt").to("cuda")
        ids = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        texts.append(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return texts


def _compare(ref: list[torch.Tensor], other: list[torch.Tensor], sequences: torch.Tensor) -> dict:
    """KL(ref || other), top-1 agreement, and the perplexity of ``other`` on the text."""
    kl_sum = agree = nll = count = 0.0
    for r, o, seq in zip(ref, other, sequences):
        r, o = r[:-1].cuda().float(), o[:-1].cuda().float()
        kl_sum += (r.exp() * (r - o)).sum().item()
        agree += (r.argmax(-1) == o.argmax(-1)).sum().item()
        nll -= o.gather(1, seq[1:, None].cuda()).sum().item()
        count += r.shape[0]
    return {"kl_vs_ref": kl_sum / count, "top1_agreement": agree / count, "perplexity": math.exp(nll / count)}


def main() -> None:
    args = _parser().parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    text = "\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if t.strip())
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    sequences = ids[: args.num_seqs * args.seq_len].view(args.num_seqs, args.seq_len)

    adapter_dir = Path(args.adapter_dir)
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    adapter = torch.load(adapter_dir / "adapter_model.pt", map_location="cpu")
    rank, alpha = adapter_cfg["lora_rank"], adapter_cfg["lora_alpha"]

    logprobs, generations = {}, {}

    def record(name, model):
        print(f"--- {name}", flush=True)
        logprobs[name] = _logprobs(model, sequences)
        generations[name] = _generate(model, tokenizer, args.new_tokens)

    def attach_adapter(model):
        add_lora_adapters(model, SimpleNamespace(lora_targets=adapter_cfg["lora_targets"], lora_rank=rank, lora_alpha=alpha))
        missing, unexpected = model.load_state_dict(adapter, strict=False)
        if unexpected or any("lora" in key for key in missing):
            raise ValueError(f"adapter did not load: unexpected={unexpected[:3]}")

    # BF16, with and without the adapter.
    model = _load(args.model_id)
    record("bf16", model)
    attach_adapter(model)
    record("bf16_lora", model)
    del model
    _free()

    # Fake-quant path (the model the experiments evaluate).
    model = _load(args.model_id)
    quantize_gate_up_projections(model, bits=2, group_size=32)
    record("fake_q2", model)
    attach_adapter(model)
    record("fake_q2_lora", model)
    del model
    _free()

    # Real packed path.
    model = _load(args.model_id)
    pack_gate_up(model, group_size=32)
    record("packed_q2", model)
    load_lora(model, adapter, rank, alpha)
    record("packed_q2_lora", model)
    del model
    _free()

    names = list(logprobs)
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "adapter": str(adapter_dir),
        "data": f"wikitext-2-raw-v1 test, {args.num_seqs} x {args.seq_len} tokens",
        "vs_bf16": {n: _compare(logprobs["bf16"], logprobs[n], sequences) for n in names},
        "packed_vs_fake": {
            "q2": _compare(logprobs["fake_q2"], logprobs["packed_q2"], sequences),
            "q2_lora": _compare(logprobs["fake_q2_lora"], logprobs["packed_q2_lora"], sequences),
        },
        "generations": {p: {n: generations[n][i] for n in names} for i, p in enumerate(PROMPTS)},
    }

    print("\n| Model | Perplexity | KL vs BF16 | Top-1 agreement vs BF16 |\n|---|---:|---:|---:|")
    for n, r in report["vs_bf16"].items():
        print(f"| {n} | {r['perplexity']:.3f} | {r['kl_vs_ref']:.4f} | {100 * r['top1_agreement']:.2f}% |")
    print("\n| Packed vs fake-quant | KL | Top-1 agreement |\n|---|---:|---:|")
    for n, r in report["packed_vs_fake"].items():
        print(f"| {n} | {r['kl_vs_ref']:.5f} | {100 * r['top1_agreement']:.2f}% |")
    for prompt, outs in report["generations"].items():
        print(f"\n### {prompt}")
        for n, t in outs.items():
            print(f"[{n}] {t!r}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"accuracy_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

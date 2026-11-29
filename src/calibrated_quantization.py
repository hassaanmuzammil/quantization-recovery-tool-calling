"""Quantize MLP gate/up projections with GPTQ or AWQ and save a BF16 checkpoint.

Calibrated counterparts to ``gate_up_quantization.py`` (plain round-to-nearest).
Both methods use llm-compressor's reference implementations with default
hyperparameters and the same scheme as our RTN baseline: asymmetric int,
groups of 32 along the input dimension, gate_proj/up_proj only.

The quantized weights are dequantized back to BF16 ("fake quant") and saved as
a plain Hugging Face checkpoint, so it loads exactly like the RTN ``q2`` model
in the existing benchmark, KD and BFCL pipelines.

AWQ folds its per-channel scales into ``post_attention_layernorm`` (the layer
that feeds gate/up), so those norm weights differ from the base model. That
rescaling is mathematically neutral before quantization and is part of AWQ.

Example:
    python -m src.calibrated_quantization --method gptq \
        --model <bf16 model dir> --output <output dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
from itertools import islice
from pathlib import Path

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.quantization.lifecycle.forward import fake_quantize
from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQMapping, AWQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config_compat import write_legacy_rope_keys

TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
TARGETS = [r"re:.*mlp\.gate_proj$", r"re:.*mlp\.up_proj$"]
# Only the norm -> gate/up mapping: the default Qwen3 mappings would also
# rescale attention and down_proj, which we keep identical to the base model.
AWQ_MAPPINGS = [
    AWQMapping(
        smooth_layer=r"re:.*post_attention_layernorm$",
        balance_layers=[r"re:.*mlp\.gate_proj$", r"re:.*mlp\.up_proj$"],
    )
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=("gptq", "awq"), required=True)
    parser.add_argument("--model", required=True, help="BF16 source model")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bits", type=int, choices=(2, 4), default=2)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument(
        "--calib-offset",
        type=int,
        default=10_000,
        help="Skip this many OpenHermes rows so calibration does not overlap "
        "the OpenHermes-10k KD training set",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--calib-data",
        default=None,
        help="Local path to openhermes.json; use on nodes without internet "
        "instead of streaming teknium/openhermes from the Hub",
    )
    return parser


def _calibration_set(tokenizer, args: argparse.Namespace) -> Dataset:
    """OpenHermes rows rendered with the model's chat template."""
    if args.calib_data:
        stream = load_dataset(
            "json", data_files=str(Path(args.calib_data).expanduser()), split="train", streaming=True
        )
    else:
        stream = load_dataset("teknium/openhermes", split="train", streaming=True)
    rows = []
    for example in islice(stream, args.calib_offset, None):
        user = "\n\n".join(
            example[k].strip() for k in ("instruction", "input") if example.get(k, "").strip()
        )
        answer = example.get("output", "").strip()
        if not user or not answer:
            continue
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            tokenize=False,
        )
        rows.append(
            tokenizer(
                text,
                max_length=args.max_seq_length,
                truncation=True,
                add_special_tokens=False,
            )
        )
        if len(rows) == args.num_samples:
            break
    return Dataset.from_list([dict(r) for r in rows])


def _recipe(args: argparse.Namespace, weights: QuantizationArgs):
    groups = {"gate_up": QuantizationScheme(targets=TARGETS, weights=weights)}
    if args.method == "gptq":
        return [GPTQModifier(config_groups=groups, ignore=["lm_head"])]
    return [
        AWQModifier(mappings=AWQ_MAPPINGS),
        QuantizationModifier(config_groups=groups, ignore=["lm_head"]),
    ]


@torch.no_grad()
def _dequantized_state_dict(model, weights: QuantizationArgs) -> dict[str, torch.Tensor]:
    """State dict with every quantized weight replaced by dequant(quant(W))."""
    state = {}
    quantized = 0
    for name, module in model.named_modules():
        for pname, param in module.named_parameters(recurse=False):
            if pname.startswith(("weight_scale", "weight_zero_point", "weight_g_idx")):
                continue  # quantization metadata, not part of the BF16 model
            state[f"{name}.{pname}" if name else pname] = param.detach().to("cpu", torch.bfloat16)
        if hasattr(module, "weight_scale"):
            if not name.endswith(("gate_proj", "up_proj")):
                raise RuntimeError(f"Unexpected quantized module: {name}")
            w = fake_quantize(
                module.weight.float(),
                module.weight_scale.float(),
                module.weight_zero_point,
                weights,
            )
            state[f"{name}.weight"] = w.to("cpu", torch.bfloat16)
            quantized += 1
    expected = 2 * model.config.num_hidden_layers
    if quantized != expected:
        raise RuntimeError(f"Quantized {quantized} modules, expected {expected}")
    return state


def main() -> None:
    args = _parser().parse_args()
    weights = QuantizationArgs(
        num_bits=args.bits,
        type="int",
        symmetric=False,
        strategy="group",
        group_size=args.group_size,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device
    )
    calibration = _calibration_set(tokenizer, args)
    print(f"Calibrating {args.method} W{args.bits} g{args.group_size} on {len(calibration)} samples")

    oneshot(
        model=model,
        dataset=calibration,
        recipe=_recipe(args, weights),
        max_seq_length=args.max_seq_length,
        num_calibration_samples=len(calibration),
    )
    state = _dequantized_state_dict(model, weights)
    del model
    torch.cuda.empty_cache()

    # Reload a clean BF16 model so no quantization config or scale tensors leak
    # into the saved checkpoint, then load the fake-quantized weights into it.
    clean = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    missing, unexpected = clean.load_state_dict(state, strict=False)
    if unexpected or any(k != "lm_head.weight" for k in missing):
        raise RuntimeError(f"State dict mismatch: missing={missing} unexpected={unexpected}")
    if clean.config.tie_word_embeddings:
        clean.tie_weights()

    output = Path(args.output).expanduser()
    clean.save_pretrained(output)
    write_legacy_rope_keys(output)
    # Copy the source tokenizer files verbatim: re-saving with transformers 5.x
    # writes a tokenizer_config that the bfcl/sglang env (transformers 4.x)
    # cannot load, and quantization does not change the tokenizer.
    source = Path(args.model).expanduser()
    for name in TOKENIZER_FILES:
        if (source / name).exists():
            shutil.copy(source / name, output / name)
    (output / "calibrated_quantization.json").write_text(
        json.dumps(vars(args) | {"num_calibration_samples": len(calibration)}, indent=2)
    )
    print(f"Saved BF16 fake-quantized model to {output}")


if __name__ == "__main__":
    main()

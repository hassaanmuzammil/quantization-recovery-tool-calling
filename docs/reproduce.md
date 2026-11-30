# Reproduce

All commands run from the repository root unless stated otherwise. A CUDA GPU
is required (≥40 GB for KD training; 2 GPUs optional).

## 1. Environments

Training, quantization and general benchmarks (transformers 5.x):

```bash
git clone https://github.com/hassaanmuzammil/quantization-recovery-tool-calling.git
cd quantization-recovery-tool-calling
conda create -y -n qrtc python=3.12
conda activate qrtc
pip install -r requirements.txt
```

BFCL serving and scoring (vLLM on transformers 4.x):

```bash
conda create -y -n bfcl python=3.12
conda activate bfcl
pip install bfcl-eval vllm "transformers<5"
```

Common settings (every shell):

```bash
export PYTHONNOUSERSITE=1
export HF_HOME=$PWD/.hf
export MODELS=$PWD/models
mkdir -p "$MODELS" datasets
```

## 2. Hugging Face login

Accept the terms of `Salesforce/xlam-function-calling-60k` on Hugging Face, then:

```bash
conda activate qrtc
hf auth login
```

## 3. Base model

```bash
export BF16=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554'))")
echo "$BF16"
```

## 4. Datasets

OpenHermes-10k (KD data):

```bash
sed -i.bak 's/^DATASET_NAME = .*/DATASET_NAME = "openhermes"/' scripts/download_hf_dataset.py
python -m scripts.download_hf_dataset
```

xLAM-10k (tool-calling KD/SFT data, Qwen chat-template format):

```bash
sed -i.bak 's/^DATASET_NAME = .*/DATASET_NAME = "xlam"/' scripts/download_hf_dataset.py
python -m scripts.download_hf_dataset
mv scripts/download_hf_dataset.py.bak scripts/download_hf_dataset.py
wc -l datasets/openhermes_10k.jsonl datasets/xlam_function_calling_10k.jsonl   # 10000 each
```

## 5. Quantized models

q2 RTN (gate/up, 2-bit, group 32):

```bash
python -m src.prepare_degraded --teacher-model "$BF16" --output "$MODELS/q2-rtn" \
  --method gate-up-quantization --bits 2 --group-size 32 --device cuda:0 --dtype bfloat16
```

q4 RTN:

```bash
python -m src.prepare_degraded --teacher-model "$BF16" --output "$MODELS/q4-rtn" \
  --method gate-up-quantization --bits 4 --group-size 32 --device cuda:0 --dtype bfloat16
```

q2 AWQ and q2 GPTQ (calibrated on 256 OpenHermes rows after row 10,000):

```bash
python -m src.calibrated_quantization --method awq  --bits 2 --group-size 32 --model "$BF16" --output "$MODELS/q2-awq"
python -m src.calibrated_quantization --method gptq --bits 2 --group-size 32 --model "$BF16" --output "$MODELS/q2-gptq"
```

Verify the 2-bit grid:

```bash
for m in q2-rtn q2-awq q2-gptq; do
  python -m src.verify_quantization --model "$MODELS/$m" --bits 2 --group-size 32 | grep -v "invalid_groups=0/" ; done
```

## 6. Recovery training

Shared recipe: LoRA rank/alpha 64/64 on gate/up, lr `5e-4`, 1 epoch, seq 2048,
seed 1234, effective batch 32 (batch 1 × gradient accumulation 32).

KD on OpenHermes-10k (repeat for `q2-rtn`, `q2-awq`, `q2-gptq`):

```bash
M=q2-rtn
torchrun --standalone --nproc_per_node=2 -m src.recover_lora \
  --teacher-model "$BF16" --degraded-model "$MODELS/$M" \
  --output-dir outputs/${M}_openhermes --batch-size 1 \
  train --synthetic-data datasets/openhermes_10k.jsonl --checkpoint ckpts/${M}_openhermes
```

KD on xLAM-10k:

```bash
torchrun --standalone --nproc_per_node=2 -m src.recover_lora \
  --teacher-model "$BF16" --degraded-model "$MODELS/q2-rtn" \
  --output-dir outputs/q2-rtn_xlam --batch-size 1 \
  train --synthetic-data datasets/xlam_function_calling_10k.jsonl --checkpoint ckpts/q2-rtn_xlam
```

SFT on xLAM-10k (q2 RTN):

```bash
torchrun --standalone --nproc_per_node=2 -m src.recover_lora \
  --degraded-model "$MODELS/q2-rtn" \
  --output-dir outputs/q2-rtn_xlam_sft --batch-size 1 \
  train --loss sft --synthetic-data datasets/xlam_function_calling_10k.jsonl --checkpoint ckpts/q2-rtn_xlam_sft
```

SFT on xLAM-10k (BF16 control):

```bash
torchrun --standalone --nproc_per_node=2 -m src.recover_lora \
  --degraded-model "$BF16" --lora-targets gate_proj,up_proj \
  --output-dir outputs/bf16_xlam_sft --batch-size 1 \
  train --loss sft --synthetic-data datasets/xlam_function_calling_10k.jsonl --checkpoint ckpts/bf16_xlam_sft
```

Single GPU: replace `torchrun --standalone --nproc_per_node=2` with `python`.
Resume: add `--resume` after `train`.

## 7. General benchmarks (HellaSwag, MMLU, IFEval)

BF16:

```bash
for b in hellaswag mmlu ifeval; do
  python -m benchmarks.run_benchmark --benchmark $b --method original --model "$BF16" --device cuda:0 --batch-size 4
done
```

Quantized, before recovery (repeat for each model in `$MODELS`):

```bash
M=q2-rtn
for b in hellaswag mmlu ifeval; do
  python -m benchmarks.run_benchmark --benchmark $b --method degraded --model qwen3_4b_$M \
    --degraded-model "$MODELS/$M" --device cuda:0 --batch-size 4
done
```

Recovered (adapter on top of its base; repeat for each run in `ckpts/`):

```bash
M=q2-rtn; RUN=q2-rtn_openhermes
for b in hellaswag mmlu ifeval; do
  python -m benchmarks.run_benchmark --benchmark $b --method recovered --model qwen3_4b_$RUN \
    --degraded-model "$MODELS/$M" --adapter-dir ckpts/$RUN/_latest --device cuda:0 --batch-size 4
done
```

Results: `benchmarks/outputs/<benchmark>_<model>_<method>/results_<timestamp>.json`.

## 8. Merge adapters

```bash
M=q2-rtn; RUN=q2-rtn_openhermes
python -m src.merge_recover_lora --base-model "$MODELS/$M" \
  --adapter-dir ckpts/$RUN/_latest --output-dir "$MODELS/$RUN" --dtype bfloat16
```

BF16 control: `--base-model "$BF16" --adapter-dir ckpts/bf16_xlam_sft/_latest --output-dir "$MODELS/bf16_xlam_sft"`.

## 9. Serving copies for BFCL

Writes `<model>-vllm` with a transformers-4.x-readable config (top-level
`rope_theta`, `torch_dtype`, 32k context). Run for every model to be served.

```bash
make_vllm_copy() {
  SRC="${1%/}"; DST="$SRC-vllm"
  [ -e "$DST" ] && { echo "exists: $DST"; return; }
  cp -r "$SRC" "$DST"
  python - "$DST/config.json" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p))
rope = c.get("rope_parameters") or {}
c["max_position_embeddings"] = min(c.get("max_position_embeddings", 32768), 32768)
if c.get("rope_theta") is None:
    if rope.get("rope_theta") is None:
        sys.exit(f"no rope_theta in {p}")
    c["rope_theta"] = rope["rope_theta"]
if "rope_scaling" not in c:
    extra = {k: v for k, v in rope.items() if k != "rope_theta"}
    c["rope_scaling"] = extra if extra.get("rope_type", "default") != "default" else None
c.setdefault("torch_dtype", c.get("dtype", "bfloat16"))
json.dump(c, open(p, "w"), indent=2)
print(p, c["max_position_embeddings"], c["rope_theta"], c["rope_scaling"], c["torch_dtype"])
PY
}

for m in q2-rtn q4-rtn q2-awq q2-gptq q2-rtn_openhermes q2-awq_openhermes q2-gptq_openhermes \
         q2-rtn_xlam q2-rtn_xlam_sft bf16_xlam_sft; do
  make_vllm_copy "$MODELS/$m"     # expect: 32768 5000000 None bfloat16
done
```

## 10. BFCL (six categories, FC mode)

```bash
conda activate bfcl
BF=$PWD/benchmarks/gorilla/berkeley-function-call-leaderboard
CATS="simple_python,multiple,parallel,live_simple,live_multiple,live_irrelevance"
cd "$BF"

run_bfcl() {   # run_bfcl <model dir> <run name>
  bfcl generate --model Qwen/Qwen3-4B-Instruct-2507-FC --test-category "$CATS" \
    --backend vllm --num-gpus 1 --gpu-memory-utilization 0.9 \
    --local-model-path "$1" --result-dir "$BF/result/$2" \
  && bfcl evaluate --model Qwen/Qwen3-4B-Instruct-2507-FC --test-category "$CATS" \
    --result-dir "$BF/result/$2" --score-dir "$BF/score/$2"
}

run_bfcl "$BF16" qwen_bf16
run_bfcl "$MODELS/q2-rtn-vllm"             qwen_q2
run_bfcl "$MODELS/q4-rtn-vllm"             qwen_q4
run_bfcl "$MODELS/q2-awq-vllm"             qwen_awq2
run_bfcl "$MODELS/q2-gptq-vllm"            qwen_gptq2
run_bfcl "$MODELS/q2-rtn_openhermes-vllm"  qwen_q2_openhermes
run_bfcl "$MODELS/q2-awq_openhermes-vllm"  qwen_awq2_openhermes
run_bfcl "$MODELS/q2-gptq_openhermes-vllm" qwen_gptq2_openhermes
run_bfcl "$MODELS/q2-rtn_xlam-vllm"        qwen_q2_xlam
run_bfcl "$MODELS/q2-rtn_xlam_sft-vllm"    qwen_q2_xlam_sft
run_bfcl "$MODELS/bf16_xlam_sft-vllm"      qwen_bf16_xlam_sft
cd -
```

Scores: `$BF/score/<run>/data_overall.csv` and per-category JSON files.

## 11. Formatting-repaired BFCL scores (diagnostic)

```bash
conda activate bfcl
BF=$PWD/benchmarks/gorilla/berkeley-function-call-leaderboard
python -m scripts.repair_bfcl_results --result-dir "$BF/result/qwen_q2_openhermes" --output-dir "$BF/result/qwen_q2_openhermes_repaired"
cd "$BF"
bfcl evaluate --model Qwen/Qwen3-4B-Instruct-2507-FC --test-category "$CATS" \
  --result-dir "$BF/result/qwen_q2_openhermes_repaired" --score-dir "$BF/score/qwen_q2_openhermes_repaired"
cd -
```

## 12. Report figures

```bash
conda activate qrtc
python scripts/make_progress_1_figures.py     # writes docs/figures/p1_*.png
```

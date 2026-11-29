# Allocate H100 GPU
salloc -p GPU-shared --gres=gpu:h100-80:1 -t 03:00:00

# List your jobs
squeue -u $USER

# Attach second terminal to existing allocation
srun --jobid=JOB_ID --overlap --pty bash

# Monitor GPU continuously
watch nvidia-smi

# Cancel job
scancel JOB_ID

# Download models/datasets into $HF_HOME/hub (run on coe-hpc1, which has internet)
bash scripts/download_hf_model.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554
bash scripts/download_hf_model.sh Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
bash scripts/download_hf_model.sh teknium/openhermes "" dataset
bash scripts/download_hf_model.sh Rowan/hellaswag "" dataset

python -m benchmarks.run_benchmark \
  --benchmark hellaswag \
  --method degraded \
  --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
  --degraded-model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-q2-gate-up-g32 \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 4

python -m src.prepare_degraded \
    --teacher-model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
    --output ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-q2-gate-up-g32 \
    --device cuda:0 \
    --dtype bfloat16 \
    --method gate-up-quantization \
    --bits 2 \
    --group-size 32

# Calibrated 2-bit gate/up quantization (GPTQ / AWQ), saved as BF16
python -m src.calibrated_quantization \
  --method awq \
  --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-awq2-gate-up-g32

python -m src.calibrated_quantization \
  --method gptq \
  --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-gptq2-gate-up-g32

python -m src.verify_quantization \
  --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-q2-gate-up-g32 \
  --bits 2 \
  --group-size 32

python -m src.recover_lora \
  --teacher-model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output-dir outputs/recover_lora \
  --device cuda:0 \
  --dtype bfloat16 \
  --synthetic-samples 10000 \
  generate-synthetic

python -m src.recover_lora \
  --teacher-model ~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6 \
  --degraded-model ~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct-degraded \
  --device cuda:0 \
  --dtype bfloat16 \
  train \
  --synthetic-data outputs/recover_lora/synthetic.jsonl \
  --checkpoint outputs/recover_lora/ckpts/adapter \
  --log-dir outputs/recover_lora/logs

python -m src.merge_recover_lora \
  --base-model ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-q2-gate-up-g32 \
  --adapter-dir ~/Desktop/quantization-recovery-tool-calling/ckpts/qwen3_4b_q2_gate_up_g32_openhermes/_latest \
  --output-dir ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-q2-gate-up-g32-openhermes \
  --dtype bfloat16

bfcl generate \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --test-category live_simple \
  --backend sglang \
  --num-gpus 1 \
  --local-model-path ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554 \
  --gpu-memory-utilization 0.75 \
  --result-dir result/qwen_bf16 \
  --allow-overwrite

bfcl evaluate \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --test-category live_simple \
  --result-dir result/qwen_bf16 \
  --score-dir score/qwen_bf16

python -m scripts.repair_bfcl_results.py \
  --result-dir result/qwen_q2_openhermes \
  --output-dir result/qwen_q2_openhermes_repaired
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

model_id = "Qwen/Qwen3.5-4B"
# model_id = "Qwen/Qwen3-4B-Instruct-2507"
# model_id = "meta-llama/Llama-3.2-1B-Instruct"

# Qwen3.5 thinks before answering unless this is False (ignored by other models).
enable_thinking = False

tokenizer = AutoTokenizer.from_pretrained(model_id)

# Qwen3.5 is a vision-language checkpoint; AutoModelForCausalLM loads only its
# text model (Qwen3_5ForCausalLM) and skips the vision encoder weights.
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype="auto",
    device_map="auto",
)

messages = [
    {"role": "user", "content": "Explain gradient descent simply."}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=enable_thinking,
)

inputs = tokenizer(text, return_tensors="pt").to(model.device)

# Streams tokens directly to stdout
streamer = TextStreamer(
    tokenizer,
    skip_prompt=True,
    skip_special_tokens=True,
)

with torch.no_grad():
    model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        streamer=streamer,
    )

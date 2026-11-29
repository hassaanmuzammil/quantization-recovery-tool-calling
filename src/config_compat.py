"""Keep saved checkpoints readable by transformers 4.x (the BFCL vLLM/SGLang env).

transformers 5.x writes RoPE settings only as ``rope_parameters`` in
config.json. transformers 4.x ignores that key and reads a top-level
``rope_theta`` instead, silently falling back to its default (10,000 for
Qwen3, which was trained with 5,000,000) when it is missing. vLLM and SGLang
then run the model with the wrong position encoding. This module adds the
legacy keys next to ``rope_parameters`` so both versions read the same value.
"""

from __future__ import annotations

import json
from pathlib import Path


def add_legacy_rope_keys(config: dict) -> dict:
    """Return ``config`` with top-level ``rope_theta``/``rope_scaling`` derived from ``rope_parameters``."""
    rope = config.get("rope_parameters")
    if not isinstance(rope, dict) or "rope_theta" not in rope:
        return config
    config = dict(config)
    config["rope_theta"] = rope["rope_theta"]
    if "rope_scaling" not in config or config["rope_scaling"] is None:
        scaling = {key: value for key, value in rope.items() if key != "rope_theta"}
        config["rope_scaling"] = None if scaling.get("rope_type", "default") == "default" else scaling
    if "dtype" in config and "torch_dtype" not in config:
        config["torch_dtype"] = config["dtype"]
    return config


def write_legacy_rope_keys(model_dir: str | Path) -> None:
    """Patch ``<model_dir>/config.json`` in place after ``save_pretrained``."""
    path = Path(model_dir) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    patched = add_legacy_rope_keys(config)
    if patched != config:
        path.write_text(json.dumps(patched, indent=2) + "\n", encoding="utf-8")

"""Synthetic PEFT LoRA fixtures for testing cart audit without downloading models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cart.safetensors_io import write_safetensors


def make_synthetic_lora(
    target_dir: Path,
    *,
    base_model: str = "Qwen/Qwen3-4B",
    revision: str | None = "1cfa9a7208912126459214e8b04321603b3df60c",
    rank: int = 2,
    lora_alpha: float = 4.0,
    extra_config: dict[str, Any] | None = None,
    tensors: dict[str, list[list[float]]] | None = None,
    dtype: str = "F32",
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
) -> Path:
    """Create a minimal PEFT LoRA folder on disk."""
    target_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": rank,
        "lora_alpha": lora_alpha,
        "target_modules": ["q_proj", "v_proj"],
        "bias": "none",
    }
    if revision is not None:
        config["revision"] = revision
    if extra_config:
        config.update(extra_config)

    (target_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    if chat_template is not None:
        (target_dir / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": chat_template}), encoding="utf-8"
        )

    if tensors is None:
        # Default non-trivial rank-2 LoRA on 1 module: A=(2, 4), B=(4, 2)
        # With A = [[1,0,0,0],[0,1,0,0]] and B = [[1,0],[0,1],[0,0],[0,0]],
        # ||BA||_F = sqrt(2), scaled by lora_alpha/r = 2.0 -> 2*sqrt(2) ~= 2.8284
        tensors = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        }

    write_safetensors(
        target_dir / "adapter_model.safetensors",
        tensors,
        dtype=dtype,
        metadata={"format": "pt"},
    )
    return target_dir

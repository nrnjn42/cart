"""Bridge Hugging Face PEFT LoRA adapters to Apple MLX (`mlx-lm`) format.

`mlx_lm.tuner.utils.load_adapters` expects:
  - `adapter_config.json` with `fine_tune_type`, `num_layers`, and `lora_parameters`
    (`rank`, `scale`, `dropout`, `keys`)
  - `adapters.safetensors` with `<module>.lora_a` shaped `(d_in, r)` and
    `<module>.lora_b` shaped `(r, d_out)` (transposed relative to PEFT's
    `lora_A.weight` `(r, d_in)` and `lora_B.weight` `(d_out, r)`).

This module detects native MLX adapters and converts standard PEFT LoRA adapters
on CPU with NumPy only (no `torch` or `mlx` import required).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from cart.audit.provenance import collect_provenance
from cart.audit.spectral import parse_lora_pairs
from cart.safetensors_io import HAS_NUMPY, np, read_header, read_tensors, write_safetensors

_LAYER_PATH_RE = re.compile(r"^(?P<prefix>.+\.layers)\.(?P<idx>\d+)\.(?P<rel>.+)$")


def is_mlx_adapter_dir(adapter_dir: Path) -> bool:
    """Return True if `adapter_dir` is already in native `mlx-lm` adapter format."""
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapters.safetensors"
    if not (cfg_path.is_file() and weights_path.is_file()):
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(cfg, dict) and "lora_parameters" in cfg and "num_layers" in cfg


def _strip_peft_prefix(module: str) -> str:
    """Strip PEFT wrapper prefixes (`base_model.model.`) to match MLX module paths."""
    if module.startswith("base_model.model."):
        return module[len("base_model.model.") :]
    if module.startswith("base_model."):
        return module[len("base_model.") :]
    return module


def _peft_scale(module: str, rank: int, config: dict[str, Any]) -> float:
    if rank <= 0:
        return 1.0
    alpha = float(config.get("lora_alpha", rank))
    alpha_pattern = config.get("alpha_pattern")
    if isinstance(alpha_pattern, dict):
        for pat, val in alpha_pattern.items():
            if module.endswith(pat) or pat in module:
                alpha = float(val)
                break
    if config.get("use_rslora"):
        return alpha / math.sqrt(float(rank))
    return alpha / float(rank)


def convert_peft_to_mlx_adapter(
    peft_dir: Path,
    out_dir: Path,
    *,
    num_model_layers: int | None = None,
    output_dtype: str = "F32",
) -> Path:
    """Convert a Hugging Face PEFT LoRA directory into an `mlx-lm` adapter directory.

    Exact mathematical identity:
        PEFT: y = x W^T + s_peft * (x A^T) B^T,  A: (r, d_in), B: (d_out, r)
        MLX:  y = x W^T + s_mlx  * (x lora_a) lora_b,  lora_a: (d_in, r), lora_b: (r, d_out)
    so `lora_a = A.T` and `lora_b = B.T`.

    When layers have heterogeneous ranks (`rank_pattern`) or scales (`alpha_pattern`),
    all pairs are zero-padded to `max_rank`, each layer's exact scale is folded into
    `lora_b`, and MLX `scale` is set to `1.0`.
    """
    if not HAS_NUMPY:
        raise RuntimeError(
            "NumPy is required to convert PEFT adapters for MLX. "
            "Install with: uv pip install -e ."
        )

    prov = collect_provenance(peft_dir)
    if prov.config is None or prov.weights_path is None:
        raise ValueError(
            f"Adapter at {peft_dir} is missing PEFT adapter_config.json or safetensors weights."
        )

    peft_type = str(prov.config.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise ValueError(
            f"Unsupported PEFT adapter type {peft_type!r} for macos-mlx backend; only LORA is supported."
        )

    header = read_header(prov.weights_path)
    pairs = parse_lora_pairs(list(header.tensors.keys()))
    complete_pairs = {
        mod: pair for mod, pair in pairs.items() if "A" in pair and "B" in pair
    }
    if not complete_pairs:
        raise ValueError(f"No LoRA A/B tensor pairs found in {prov.weights_path}.")

    needed_keys = [k for pair in complete_pairs.values() for k in pair.values()]
    _, tensors = read_tensors(prov.weights_path, names=needed_keys)

    # First pass: inspect ranks, scales, and layer indices across all modules.
    layer_records: list[tuple[str, Any, Any, int, float]] = []
    target_keys: set[str] = set()
    max_layer_idx = -1
    ranks_seen: set[int] = set()
    scales_seen: list[float] = []

    for mod in sorted(complete_pairs.keys()):
        pair = complete_pairs[mod]
        a = np.asarray(tensors[pair["A"]], dtype=np.float32)  # (r, d_in)
        b = np.asarray(tensors[pair["B"]], dtype=np.float32)  # (d_out, r)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(
                f"Malformed LoRA pair for {mod}: A shape {a.shape}, B shape {b.shape}."
            )
        r_layer = int(a.shape[0])
        scale_layer = _peft_scale(mod, r_layer, prov.config)
        mlx_mod = _strip_peft_prefix(mod)

        match = _LAYER_PATH_RE.match(mlx_mod)
        if match:
            max_layer_idx = max(max_layer_idx, int(match.group("idx")))
            target_keys.add(match.group("rel"))
        else:
            target_keys.add(mlx_mod)

        ranks_seen.add(r_layer)
        scales_seen.append(scale_layer)
        layer_records.append((mlx_mod, a, b, r_layer, scale_layer))

    max_rank = max(ranks_seen)
    first_scale = scales_seen[0]
    heterogeneous_scale = any(abs(s - first_scale) > 1e-9 for s in scales_seen)
    heterogeneous_rank = len(ranks_seen) > 1
    fold_scale = heterogeneous_scale or heterogeneous_rank
    mlx_scale = 1.0 if fold_scale else float(first_scale)

    mlx_tensors: dict[str, Any] = {}
    for mlx_mod, a, b, r_layer, scale_layer in layer_records:
        lora_a = np.ascontiguousarray(a.T)  # (d_in, r_layer)
        lora_b = np.ascontiguousarray(b.T)  # (r_layer, d_out)
        if fold_scale:
            lora_b = lora_b * np.float32(scale_layer)
        if r_layer < max_rank:
            pad = max_rank - r_layer
            lora_a = np.pad(lora_a, ((0, 0), (0, pad)), mode="constant")
            lora_b = np.pad(lora_b, ((0, pad), (0, 0)), mode="constant")
        mlx_tensors[f"{mlx_mod}.lora_a"] = lora_a
        mlx_tensors[f"{mlx_mod}.lora_b"] = lora_b

    if num_model_layers is not None and num_model_layers > 0:
        num_layers = int(num_model_layers)
    elif max_layer_idx >= 0:
        num_layers = max_layer_idx + 1
    else:
        num_layers = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        out_dir / "adapters.safetensors",
        mlx_tensors,
        dtype=output_dtype,
        metadata={"format": "mlx", "converted_from": "peft"},
    )
    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": max_rank,
            "scale": mlx_scale,
            "dropout": 0.0,
            "keys": sorted(target_keys),
        },
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(mlx_cfg, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir

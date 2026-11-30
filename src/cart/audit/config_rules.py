"""Pre-flight compatibility rules for vLLM, SGLang, and PEFT LoRA configs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class Finding:
    """One structured audit finding with severity and target engine."""

    code: str
    severity: Severity
    engine: str
    message: str
    field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_adapter_config(config: dict[str, Any] | None) -> list[Finding]:
    """Check adapter_config.json against known vLLM, SGLang, and PEFT pitfalls."""
    findings: list[Finding] = []
    if config is None:
        findings.append(
            Finding(
                code="CART_CFG_MISSING",
                severity="error",
                engine="peft",
                field="adapter_config.json",
                message="Missing or unreadable adapter_config.json.",
            )
        )
        return findings

    peft_type = config.get("peft_type")
    if peft_type != "LORA":
        findings.append(
            Finding(
                code="CART_CFG_PEFT_TYPE",
                severity="error" if not peft_type else "warning",
                engine="vllm/sglang",
                field="peft_type",
                message=(
                    f"peft_type is {peft_type!r}; vLLM and SGLang multi-LoRA kernels "
                    "expect 'LORA'."
                ),
            )
        )

    base_model = config.get("base_model_name_or_path")
    if not base_model or not isinstance(base_model, str):
        findings.append(
            Finding(
                code="CART_CFG_BASE_MODEL",
                severity="error",
                engine="peft",
                field="base_model_name_or_path",
                message="Missing base_model_name_or_path; cannot verify base model identity.",
            )
        )
    else:
        stripped = base_model.strip()
        if (
            stripped.startswith(("/", "./", "../", "~"))
            or (len(stripped) >= 2 and stripped[1] == ":")
            or "\\" in stripped
        ):
            findings.append(
                Finding(
                    code="CART_CFG_LOCAL_BASE_PATH",
                    severity="error",
                    engine="provenance",
                    field="base_model_name_or_path",
                    message=(
                        f"base_model_name_or_path={base_model!r} is a local path, not a "
                        "portable Hub ID; remote serving and reproducibility fail."
                    ),
                )
            )
        lower_base = stripped.lower()
        if any(tag in lower_base for tag in ("bnb-4bit", "-4bit", "gptq", "awq", "nf4", "fp4")):
            findings.append(
                Finding(
                    code="CART_CFG_QUANTIZED_BASE",
                    severity="warning",
                    engine="vllm/peft",
                    field="base_model_name_or_path",
                    message=(
                        f"Adapter trained against quantized base {base_model!r}; verify "
                        "accuracy and scaling parity before mounting on a bf16/fp16 base."
                    ),
                )
            )

    revision = config.get("revision") or config.get("base_model_revision")
    if not revision:
        findings.append(
            Finding(
                code="CART_CFG_BASE_REV",
                severity="warning",
                engine="provenance",
                field="revision",
                message=(
                    "No base model revision pinned in adapter_config.json; silent upstream "
                    "base weight updates can break this adapter."
                ),
            )
        )

    rank = config.get("r")
    valid_rank = isinstance(rank, int) and not isinstance(rank, bool) and rank > 0
    if not valid_rank:
        findings.append(
            Finding(
                code="CART_CFG_RANK",
                severity="error",
                engine="peft",
                field="r",
                message=f"Invalid LoRA rank r={rank!r}; must be a positive integer.",
            )
        )
    elif rank > 64:
        findings.append(
            Finding(
                code="CART_VLLM_HIGH_RANK",
                severity="warning",
                engine="vllm/sglang",
                field="r",
                message=(
                    f"Rank r={rank} exceeds common default max_lora_rank (16-64) in vLLM/SGLang; "
                    "pass --max-lora-rank explicitly."
                ),
            )
        )

    alpha = config.get("lora_alpha")
    valid_alpha = (
        isinstance(alpha, (int, float))
        and not isinstance(alpha, bool)
        and math.isfinite(float(alpha))
        and alpha > 0
    )
    if not valid_alpha:
        findings.append(
            Finding(
                code="CART_CFG_ALPHA",
                severity="error",
                engine="peft",
                field="lora_alpha",
                message=f"Invalid lora_alpha={alpha!r}; must be a positive finite number.",
            )
        )
    elif valid_rank:
        scale = float(alpha) / float(rank)
        if scale > 8.0 or scale < 0.05:
            findings.append(
                Finding(
                    code="CART_CFG_EXTREME_SCALE",
                    severity="warning",
                    engine="peft",
                    field="lora_alpha",
                    message=(
                        f"Unusual LoRA scaling alpha/r={scale:.3f} (alpha={alpha}, r={rank}); "
                        "check for training misconfiguration."
                    ),
                )
            )

    target_modules = config.get("target_modules")
    if not target_modules:
        findings.append(
            Finding(
                code="CART_CFG_TARGET_MODULES",
                severity="error",
                engine="peft",
                field="target_modules",
                message="target_modules is empty or missing.",
            )
        )

    rank_pattern = config.get("rank_pattern")
    if isinstance(rank_pattern, dict) and len(rank_pattern) > 0:
        findings.append(
            Finding(
                code="CART_VLLM_RANK_PATTERN",
                severity="warning",
                engine="vllm",
                field="rank_pattern",
                message=(
                    f"Non-empty rank_pattern ({len(rank_pattern)} entries). Some vLLM builds "
                    "silently ignore rank_pattern (vllm #59799); verify serving parity."
                ),
            )
        )

    alpha_pattern = config.get("alpha_pattern")
    if isinstance(alpha_pattern, dict) and len(alpha_pattern) > 0:
        findings.append(
            Finding(
                code="CART_VLLM_ALPHA_PATTERN",
                severity="warning",
                engine="vllm",
                field="alpha_pattern",
                message=(
                    f"Non-empty alpha_pattern ({len(alpha_pattern)} entries); verify per-layer "
                    "scaling parity in serving engines."
                ),
            )
        )

    modules_to_save = config.get("modules_to_save")
    if isinstance(modules_to_save, list) and len(modules_to_save) > 0:
        findings.append(
            Finding(
                code="CART_VLLM_MODULES_TO_SAVE",
                severity="warning",
                engine="vllm/sglang",
                field="modules_to_save",
                message=(
                    f"modules_to_save={modules_to_save} modifies non-LoRA modules (e.g. lm_head "
                    "or embeddings); multi-LoRA serving engines often drop or reject these."
                ),
            )
        )

    if config.get("use_dora"):
        findings.append(
            Finding(
                code="CART_VLLM_DORA",
                severity="warning",
                engine="vllm/sglang",
                field="use_dora",
                message="use_dora=True is not supported by all fused multi-LoRA serving kernels.",
            )
        )

    if config.get("use_rslora"):
        findings.append(
            Finding(
                code="CART_CFG_RSLORA",
                severity="info",
                engine="vllm/peft",
                field="use_rslora",
                message=(
                    "use_rslora=True uses alpha/sqrt(r) scaling; ensure serving engine matches."
                ),
            )
        )

    bias = config.get("bias", "none")
    if bias not in (None, "none"):
        findings.append(
            Finding(
                code="CART_VLLM_BIAS",
                severity="warning",
                engine="vllm/sglang",
                field="bias",
                message=f"bias={bias!r} is often unsupported in multi-LoRA serving engines.",
            )
        )

    return findings

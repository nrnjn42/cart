"""Provenance hashing for PEFT adapter directories (weights, config, tokenizer, chat template)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cart.audit.config_rules import Finding


@dataclass(frozen=True)
class ProvenanceInfo:
    """Collected file paths and SHA-256 digests for one adapter directory."""

    adapter_dir: Path
    config_path: Path | None
    weights_path: Path | None
    config: dict[str, Any] | None
    config_sha256: str | None
    weights_sha256: str | None
    tokenizer_sha256: str | None
    chat_template_sha256: str | None
    findings: list[Finding]


def sha256_file(path: Path) -> str:
    """Stream SHA-256 hash of a file without loading all bytes into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_provenance(adapter_dir: str | Path) -> ProvenanceInfo:
    """Inspect a local PEFT adapter directory and compute provenance digests."""
    root = Path(adapter_dir)
    findings: list[Finding] = []

    config_path = root / "adapter_config.json"
    config: dict[str, Any] | None = None
    config_hash: str | None = None
    if config_path.is_file():
        config_hash = sha256_file(config_path)
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            findings.append(
                Finding(
                    code="CART_CFG_JSON_INVALID",
                    severity="error",
                    engine="peft",
                    field="adapter_config.json",
                    message=f"Failed to parse adapter_config.json: {exc}",
                )
            )
    else:
        config_path = None

    safetensors_path = root / "adapter_model.safetensors"
    pickle_bin_path = root / "adapter_model.bin"
    weights_path: Path | None = None
    weights_hash: str | None = None
    if safetensors_path.is_file():
        weights_path = safetensors_path
        weights_hash = sha256_file(safetensors_path)
    elif pickle_bin_path.is_file():
        findings.append(
            Finding(
                code="CART_PROV_PICKLE_BIN",
                severity="error",
                engine="security",
                field="adapter_model.bin",
                message=(
                    "Found legacy pickle adapter_model.bin instead of adapter_model.safetensors; "
                    "convert to safetensors before auditing or serving."
                ),
            )
        )
        weights_hash = sha256_file(pickle_bin_path)
    else:
        findings.append(
            Finding(
                code="CART_PROV_NO_WEIGHTS",
                severity="error",
                engine="peft",
                field="adapter_model.safetensors",
                message="Missing adapter_model.safetensors in adapter directory.",
            )
        )

    tokenizer_hash: str | None = None
    for candidate in ("tokenizer.json", "tokenizer_config.json"):
        tok_path = root / candidate
        if tok_path.is_file():
            tokenizer_hash = sha256_file(tok_path)
            break

    chat_template_hash: str | None = None
    jinja_path = root / "chat_template.jinja"
    if jinja_path.is_file():
        chat_template_hash = sha256_file(jinja_path)
    else:
        tok_cfg_path = root / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            try:
                tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                template = tok_cfg.get("chat_template")
                if isinstance(template, str) and template.strip():
                    chat_template_hash = sha256_text(template)
                elif isinstance(template, list) and template:
                    chat_template_hash = sha256_text(
                        json.dumps(template, sort_keys=True, separators=(",", ":"))
                    )
            except json.JSONDecodeError:
                findings.append(
                    Finding(
                        code="CART_PROV_TOK_JSON_INVALID",
                        severity="warning",
                        engine="provenance",
                        field="tokenizer_config.json",
                        message="Could not parse tokenizer_config.json to extract chat_template.",
                    )
                )

    if chat_template_hash is None:
        findings.append(
            Finding(
                code="CART_PROV_NO_CHAT_TEMPLATE",
                severity="info",
                engine="provenance",
                field="chat_template",
                message=(
                    "No chat_template found in adapter directory; chat-template drift against "
                    "the serving engine cannot be verified automatically."
                ),
            )
        )

    return ProvenanceInfo(
        adapter_dir=root,
        config_path=config_path,
        weights_path=weights_path,
        config=config,
        config_sha256=config_hash,
        weights_sha256=weights_hash,
        tokenizer_sha256=tokenizer_hash,
        chat_template_sha256=chat_template_hash,
        findings=findings,
    )

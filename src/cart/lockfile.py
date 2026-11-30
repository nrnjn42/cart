"""Reproducible adapter.lock.json schema (CNCF ModelPack annotation ready)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cart import __version__

LOCK_VERSION = "0.1"


@dataclass
class AdapterLockEntry:
    """Content-addressed provenance and spectral summary for one LoRA adapter."""

    name: str
    source: str
    peft_type: str | None
    base_model: str | None
    base_model_revision: str | None
    rank: int | None
    lora_alpha: float | None
    config_sha256: str | None
    weights_sha256: str | None
    tokenizer_sha256: str | None
    chat_template_sha256: str | None
    num_lora_layers: int
    dead_layers: int
    total_delta_frobenius: float
    audit_status: str
    error_count: int
    warning_count: int
    lock_digest: str = ""

    def compute_digest(self) -> str:
        payload = {
            "base_model": self.base_model,
            "base_model_revision": self.base_model_revision,
            "config_sha256": self.config_sha256,
            "weights_sha256": self.weights_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "chat_template_sha256": self.chat_template_sha256,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


@dataclass
class AdapterLockfile:
    """Top-level adapter.lock.json manifest for single or composed LoRA stacks."""

    lock_version: str = LOCK_VERSION
    cart_version: str = __version__
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    adapters: list[AdapterLockEntry] = field(default_factory=list)
    pairwise_crowding: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    def write(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json(), encoding="utf-8")
        return out_path

    def modelpack_annotations(self) -> dict[str, str]:
        """Emit compact key-value annotations suitable for CNCF ModelPack manifests."""
        lock_bytes = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        lock_sha = hashlib.sha256(lock_bytes).hexdigest()
        base_models = sorted({a.base_model for a in self.adapters if a.base_model})
        return {
            "org.cart-lora.lock.version": self.lock_version,
            "org.cart-lora.lock.sha256": lock_sha,
            "org.cart-lora.adapter.count": str(len(self.adapters)),
            "org.cart-lora.base_models": ",".join(base_models),
        }

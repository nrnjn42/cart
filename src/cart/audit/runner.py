"""End-to-end pre-flight audit runner for single or stacked PEFT LoRA adapters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cart.audit.config_rules import Finding, audit_adapter_config
from cart.audit.crowding import CrowdingPairResult, compute_b_space_crowding
from cart.audit.provenance import collect_provenance
from cart.audit.spectral import SpectralSummary, audit_safetensors_spectral
from cart.lockfile import AdapterLockEntry, AdapterLockfile


@dataclass
class AdapterAuditResult:
    """Complete pre-flight audit output for one adapter."""

    name: str
    path: str
    config: dict[str, Any] | None
    config_sha256: str | None
    weights_sha256: str | None
    tokenizer_sha256: str | None
    chat_template_sha256: str | None
    spectral: SpectralSummary | None
    findings: list[Finding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    @property
    def status(self) -> str:
        if self.error_count > 0:
            return "FAIL"
        if self.warning_count > 0:
            return "WARN"
        return "PASS"

    def to_lock_entry(self) -> AdapterLockEntry:
        cfg = self.config or {}
        entry = AdapterLockEntry(
            name=self.name,
            source=self.path,
            peft_type=cfg.get("peft_type"),
            base_model=cfg.get("base_model_name_or_path"),
            base_model_revision=cfg.get("revision") or cfg.get("base_model_revision"),
            rank=cfg.get("r"),
            lora_alpha=cfg.get("lora_alpha"),
            config_sha256=self.config_sha256,
            weights_sha256=self.weights_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            chat_template_sha256=self.chat_template_sha256,
            num_lora_layers=self.spectral.num_lora_layers if self.spectral else 0,
            dead_layers=self.spectral.dead_layers if self.spectral else 0,
            total_delta_frobenius=(
                round(self.spectral.total_delta_frobenius, 6) if self.spectral else 0.0
            ),
            audit_status=self.status,
            error_count=self.error_count,
            warning_count=self.warning_count,
        )
        entry.lock_digest = entry.compute_digest()
        return entry

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "status": self.status,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "base_model": (self.config or {}).get("base_model_name_or_path"),
            "base_model_revision": (self.config or {}).get("revision")
            or (self.config or {}).get("base_model_revision"),
            "rank": (self.config or {}).get("r"),
            "lora_alpha": (self.config or {}).get("lora_alpha"),
            "digests": {
                "config_sha256": self.config_sha256,
                "weights_sha256": self.weights_sha256,
                "tokenizer_sha256": self.tokenizer_sha256,
                "chat_template_sha256": self.chat_template_sha256,
            },
            "spectral": self.spectral.to_dict() if self.spectral else None,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class AuditReport:
    """Combined audit report across 1..k adapters, including cross-adapter checks."""

    adapters: list[AdapterAuditResult]
    crowding: list[CrowdingPairResult]
    stack_findings: list[Finding]

    @property
    def total_errors(self) -> int:
        return (
            sum(a.error_count for a in self.adapters)
            + sum(sum(1 for f in c.findings if f.severity == "error") for c in self.crowding)
            + sum(1 for f in self.stack_findings if f.severity == "error")
        )

    @property
    def total_warnings(self) -> int:
        return (
            sum(a.warning_count for a in self.adapters)
            + sum(sum(1 for f in c.findings if f.severity == "warning") for c in self.crowding)
            + sum(1 for f in self.stack_findings if f.severity == "warning")
        )

    def exit_code(self, *, strict: bool = False) -> int:
        if self.total_errors > 0:
            return 1
        if strict and self.total_warnings > 0:
            return 2
        return 0

    def to_lockfile(self) -> AdapterLockfile:
        return AdapterLockfile(
            adapters=[a.to_lock_entry() for a in self.adapters],
            pairwise_crowding=[
                {
                    "adapter_a": c.adapter_a,
                    "adapter_b": c.adapter_b,
                    "shared_layers": c.shared_layers,
                    "mean_crowding": round(c.mean_crowding, 4),
                    "max_crowding": round(c.max_crowding, 4),
                    "max_principal_cos": round(c.max_principal_cos, 4),
                    "mean_excess_ratio": round(c.mean_excess_ratio, 2),
                    "max_excess_ratio": round(c.max_excess_ratio, 2),
                    "most_crowded_layer": c.most_crowded_layer,
                }
                for c in self.crowding
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "adapter_count": len(self.adapters),
                "total_errors": self.total_errors,
                "total_warnings": self.total_warnings,
            },
            "adapters": [a.to_dict() for a in self.adapters],
            "pairwise_crowding": [c.to_dict() for c in self.crowding],
            "stack_findings": [f.to_dict() for f in self.stack_findings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def format_text(self) -> str:
        lines: list[str] = []
        for adapter in self.adapters:
            cfg = adapter.config or {}
            base = cfg.get("base_model_name_or_path") or "<missing>"
            rank = cfg.get("r")
            rank_str = f"r={rank}"
            if adapter.spectral and adapter.spectral.mean_effective_rank is not None:
                rank_str = f"r={rank} (eff={adapter.spectral.mean_effective_rank:.1f})"
            frob = (
                f"{adapter.spectral.total_delta_frobenius:.3f}"
                if adapter.spectral
                else "n/a"
            )
            dead = adapter.spectral.dead_layers if adapter.spectral else 0
            n_layers = adapter.spectral.num_lora_layers if adapter.spectral else 0
            lines.append(
                f"[{adapter.status}] {adapter.name} | base={base} | {rank_str} | "
                f"layers={n_layers} (dead={dead}) | ||dW||_F={frob}"
            )
            for finding in adapter.findings:
                lines.append(
                    f"  - {finding.severity.upper():7s} [{finding.code}] ({finding.engine}): "
                    f"{finding.message}"
                )

        if self.crowding:
            lines.append("")
            lines.append("Pairwise B-Space Crowding:")
            for pair in self.crowding:
                lines.append(
                    f"  - {pair.adapter_a} <-> {pair.adapter_b}: "
                    f"shared={pair.shared_layers}, mean={pair.mean_crowding:.3f}, "
                    f"max_cos={pair.max_principal_cos:.3f}, "
                    f"excess={pair.mean_excess_ratio:.1f}x (max {pair.max_excess_ratio:.1f}x on "
                    f"{pair.most_crowded_layer or 'none'})"
                )
                for finding in pair.findings:
                    lines.append(
                        f"    * {finding.severity.upper():7s} [{finding.code}]: {finding.message}"
                    )

        if self.stack_findings:
            lines.append("")
            lines.append("Stack Checks:")
            for finding in self.stack_findings:
                lines.append(
                    f"  - {finding.severity.upper():7s} [{finding.code}] ({finding.engine}): "
                    f"{finding.message}"
                )

        lines.append("")
        lines.append(
            f"Summary: {len(self.adapters)} adapter(s), "
            f"{self.total_errors} error(s), {self.total_warnings} warning(s)."
        )
        return "\n".join(lines)


def disambiguate_adapter_names(adapter_paths: Sequence[str | Path]) -> list[str]:
    """Assign unique display names when multiple adapter paths share a basename."""
    counts: dict[str, int] = {}
    used: set[str] = set()
    names: list[str] = []
    for raw_path in adapter_paths:
        path = Path(raw_path)
        base = path.name or str(path)
        count = counts.get(base, 0) + 1
        counts[base] = count
        candidate = base if count == 1 else f"{base}#{count}"
        while candidate in used:
            count += 1
            counts[base] = count
            candidate = f"{base}#{count}"
        used.add(candidate)
        names.append(candidate)
    return names


def audit_adapters(adapter_paths: list[str | Path]) -> AuditReport:
    """Audit one or more local PEFT LoRA directories."""
    results: list[AdapterAuditResult] = []
    b_mats_by_adapter: dict[str, dict[str, Any]] = {}
    display_names = disambiguate_adapter_names(adapter_paths)

    for raw_path, name in zip(adapter_paths, display_names):
        path = Path(raw_path)
        prov = collect_provenance(path)
        findings: list[Finding] = list(prov.findings)
        findings.extend(audit_adapter_config(prov.config))

        spectral: SpectralSummary | None = None
        if prov.weights_path is not None:
            try:
                spectral, b_mats = audit_safetensors_spectral(prov.weights_path, prov.config)
                findings.extend(spectral.findings)
                b_mats_by_adapter[name] = b_mats
            except Exception as exc:  # noqa: BLE001
                findings.append(
                    Finding(
                        code="CART_SPEC_READ_ERROR",
                        severity="error",
                        engine="spectral",
                        field=prov.weights_path.name,
                        message=f"Failed to read safetensors weights: {exc}",
                    )
                )

        results.append(
            AdapterAuditResult(
                name=name,
                path=str(path),
                config=prov.config,
                config_sha256=prov.config_sha256,
                weights_sha256=prov.weights_sha256,
                tokenizer_sha256=prov.tokenizer_sha256,
                chat_template_sha256=prov.chat_template_sha256,
                spectral=spectral,
                findings=findings,
            )
        )

    stack_findings: list[Finding] = []
    if len(results) > 1:
        base_models = {
            (r.config or {}).get("base_model_name_or_path")
            for r in results
            if (r.config or {}).get("base_model_name_or_path")
        }
        if len(base_models) > 1:
            stack_findings.append(
                Finding(
                    code="CART_STACK_BASE_MISMATCH",
                    severity="error",
                    engine="compose",
                    field="base_model_name_or_path",
                    message=(
                        f"Adapters target different base models: {sorted(base_models)}. "
                        "Adapters must share one frozen base model to compose."
                    ),
                )
            )

        tok_hashes = {r.tokenizer_sha256 for r in results if r.tokenizer_sha256}
        if len(tok_hashes) > 1:
            stack_findings.append(
                Finding(
                    code="CART_STACK_TOKENIZER_DRIFT",
                    severity="warning",
                    engine="provenance",
                    field="tokenizer",
                    message=(
                        "Adapters have different tokenizer hashes (e.g., added special tokens "
                        "or modified vocab); verify vocabulary parity before composing."
                    ),
                )
            )

        chat_hashes = {r.chat_template_sha256 for r in results if r.chat_template_sha256}
        if len(chat_hashes) > 1:
            stack_findings.append(
                Finding(
                    code="CART_STACK_CHAT_TEMPLATE_DRIFT",
                    severity="warning",
                    engine="provenance",
                    field="chat_template",
                    message=(
                        "Adapters have different chat_template hashes; verify prompt formatting "
                        "before composing."
                    ),
                )
            )

    crowding_results: list[CrowdingPairResult] = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a = results[i]
            b = results[j]
            if a.name in b_mats_by_adapter and b.name in b_mats_by_adapter:
                crowding_results.append(
                    compute_b_space_crowding(
                        a.name,
                        b_mats_by_adapter[a.name],
                        b.name,
                        b_mats_by_adapter[b.name],
                    )
                )

    return AuditReport(
        adapters=results,
        crowding=crowding_results,
        stack_findings=stack_findings,
    )

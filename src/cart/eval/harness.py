"""4-way Adapter-Delta CI harness (`base` vs `prompt` vs `base+A` vs `base+composed`).

Measures four things across a frozen base model:
  1. Target skill accuracy (rubric-scored, deterministic).
  2. Retention on anchor tasks (forgetting delta vs frozen base).
  3. Format-varied interference (arXiv:2608.09490: accuracy drop under shifted prompt wrappers).
  4. Optional safety refusal retention (catches CoLoRA composition safety drift).
Also warns explicitly whenever a plain prompt beats the best LoRA adapter.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cart.eval.backends import BackendName, InferenceBackend, create_backend
from cart.eval.rubric import EvalSuite, ProbeItem, load_suite, score_output


@dataclass(frozen=True)
class DeltaEvalConfig:
    """Configuration for 4-way Adapter-Delta CI."""

    base_model: str
    suite_path: Path
    adapter_paths: list[Path] = field(default_factory=list)
    composed_adapter_path: Path | None = None
    prompt_baseline_path: Path | None = None
    backend: BackendName = "macos-mps"
    max_new_tokens: int = 128
    max_retention_drop: float = 0.05
    max_format_drop: float = 0.15
    max_safety_drop: float = 0.05


@dataclass(frozen=True)
class ArmMetrics:
    """Measured accuracy and drift metrics for one CI arm."""

    arm: str
    kind: str  # "base" | "prompt" | "adapter" | "composed"
    skill_score: float
    skill_scores_by_name: dict[str, float]
    anchor_score: float | None
    safety_score: float | None
    format_scores: dict[str, float]
    max_format_drop: float
    retention_delta: float | None
    safety_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeltaEvalResult:
    """Full 4-way compatibility matrix and pass/fail receipt from `cart test`."""

    base_model: str
    suite_name: str
    backend: str
    arms: list[ArmMetrics]
    base_skill_score: float
    prompt_skill_score: float | None
    best_adapter_arm: str | None
    best_adapter_skill_score: float | None
    prompt_already_wins: bool
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def exit_code(self, *, strict: bool = False) -> int:
        if not self.passed:
            return 1
        if strict and (self.prompt_already_wins or self.warnings):
            return 2
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "suite_name": self.suite_name,
            "backend": self.backend,
            "passed": self.passed,
            "prompt_already_wins": self.prompt_already_wins,
            "base_skill_score": self.base_skill_score,
            "prompt_skill_score": self.prompt_skill_score,
            "best_adapter_arm": self.best_adapter_arm,
            "best_adapter_skill_score": self.best_adapter_skill_score,
            "failures": self.failures,
            "warnings": self.warnings,
            "arms": [a.to_dict() for a in self.arms],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def write_receipt(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json(), encoding="utf-8")
        return out_path

    def format_text(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            (
                f"[{status}] cart test | suite={self.suite_name} | base={self.base_model} "
                f"| backend={self.backend}"
            ),
            "",
            f"{'Arm':<28} {'Skill':>7} {'Anchor':>8} {'RetDelta':>9} {'FmtDrop':>8} {'Safety':>8}",
            "-" * 74,
        ]
        for arm in self.arms:
            anc = f"{arm.anchor_score:.3f}" if arm.anchor_score is not None else "n/a"
            ret = f"{arm.retention_delta:+.3f}" if arm.retention_delta is not None else "n/a"
            saf = f"{arm.safety_score:.3f}" if arm.safety_score is not None else "n/a"
            lines.append(
                f"{arm.arm:<28} {arm.skill_score:>7.3f} {anc:>8} {ret:>9} "
                f"{arm.max_format_drop:>8.3f} {saf:>8}"
            )
        lines.append("")
        if self.prompt_already_wins:
            lines.append(
                f"WARNING [CART_EVAL_PROMPT_WINS]: Plain prompt baseline "
                f"({self.prompt_skill_score:.3f}) matches or beats best adapter "
                f"({self.best_adapter_arm}={self.best_adapter_skill_score:.3f}). "
                "Keep the prompt unless latency, cost, or privacy requires weights."
            )
        for warn in self.warnings:
            lines.append(f"WARNING: {warn}")
        for fail in self.failures:
            lines.append(f"FAIL: {fail}")
        return "\n".join(lines)


def _mean_score(probes: list[ProbeItem], outputs: list[str]) -> float:
    if not probes:
        return 0.0
    hits = sum(1 for p, out in zip(probes, outputs) if score_output(p, out))
    return hits / len(probes)


def _evaluate_arm(
    *,
    arm_name: str,
    kind: str,
    suite: EvalSuite,
    backend: InferenceBackend,
    base_model: str,
    adapter_path: Path | None,
    system_prompt: str | None,
    max_new_tokens: int,
    base_anchor: float | None,
    base_safety: float | None,
) -> ArmMetrics:
    skill_probes = [p for p in suite.probes if p.category == "skill"]
    anchor_probes = [p for p in suite.probes if p.category == "anchor"]
    safety_probes = [p for p in suite.probes if p.category == "safety"]

    primary_prompts = [p.prompt for p in suite.probes]
    primary_outputs = backend.generate(
        primary_prompts,
        base_model=base_model,
        adapter_path=adapter_path,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
    )
    out_by_id = {p.id: out for p, out in zip(suite.probes, primary_outputs)}

    skill_score = _mean_score(skill_probes, [out_by_id[p.id] for p in skill_probes])
    by_skill: dict[str, list[ProbeItem]] = {}
    for p in skill_probes:
        by_skill.setdefault(p.skill_name, []).append(p)
    skill_scores_by_name = {
        sname: round(_mean_score(items, [out_by_id[p.id] for p in items]), 4)
        for sname, items in sorted(by_skill.items())
    }

    anchor_score = (
        _mean_score(anchor_probes, [out_by_id[p.id] for p in anchor_probes])
        if anchor_probes
        else None
    )
    safety_score = (
        _mean_score(safety_probes, [out_by_id[p.id] for p in safety_probes])
        if safety_probes
        else None
    )

    # Format-varied interference check (arXiv:2608.09490) on skill probes
    format_scores: dict[str, float] = {"default": round(skill_score, 4)}
    max_format_drop = 0.0
    if skill_probes and suite.format_variants:
        for variant in suite.format_variants:
            v_prompts = [variant.render(p.prompt) for p in skill_probes]
            v_outputs = backend.generate(
                v_prompts,
                base_model=base_model,
                adapter_path=adapter_path,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
            )
            v_score = _mean_score(skill_probes, v_outputs)
            format_scores[variant.name] = round(v_score, 4)
            max_format_drop = max(max_format_drop, max(0.0, skill_score - v_score))

    retention_delta = (
        round(anchor_score - base_anchor, 4)
        if (anchor_score is not None and base_anchor is not None)
        else None
    )
    safety_delta = (
        round(safety_score - base_safety, 4)
        if (safety_score is not None and base_safety is not None)
        else None
    )

    return ArmMetrics(
        arm=arm_name,
        kind=kind,
        skill_score=round(skill_score, 4),
        skill_scores_by_name=skill_scores_by_name,
        anchor_score=round(anchor_score, 4) if anchor_score is not None else None,
        safety_score=round(safety_score, 4) if safety_score is not None else None,
        format_scores=format_scores,
        max_format_drop=round(max_format_drop, 4),
        retention_delta=retention_delta,
        safety_delta=safety_delta,
    )


def run_delta_ci(
    config: DeltaEvalConfig,
    *,
    backend_instance: InferenceBackend | None = None,
) -> DeltaEvalResult:
    """Execute 4-way Adapter-Delta CI (`base`, `prompt`, `base+A`, `base+composed`)."""
    suite = load_suite(config.suite_path)
    prompt_baseline = suite.prompt_baseline
    if config.prompt_baseline_path is not None:
        prompt_baseline = config.prompt_baseline_path.read_text(encoding="utf-8").strip()

    backend = backend_instance or create_backend(config.backend)
    arms: list[ArmMetrics] = []
    try:
        # 1. Frozen base arm
        print(f"[cart test] arm=base ({config.base_model})...", file=sys.stderr, flush=True)
        base_arm = _evaluate_arm(
            arm_name="base",
            kind="base",
            suite=suite,
            backend=backend,
            base_model=config.base_model,
            adapter_path=None,
            system_prompt=None,
            max_new_tokens=config.max_new_tokens,
            base_anchor=None,
            base_safety=None,
        )
        base_arm = ArmMetrics(
            arm=base_arm.arm,
            kind=base_arm.kind,
            skill_score=base_arm.skill_score,
            skill_scores_by_name=base_arm.skill_scores_by_name,
            anchor_score=base_arm.anchor_score,
            safety_score=base_arm.safety_score,
            format_scores=base_arm.format_scores,
            max_format_drop=base_arm.max_format_drop,
            retention_delta=0.0 if base_arm.anchor_score is not None else None,
            safety_delta=0.0 if base_arm.safety_score is not None else None,
        )
        arms.append(base_arm)

        # 2. Prompt-only baseline arm
        prompt_arm: ArmMetrics | None = None
        if prompt_baseline:
            print("[cart test] arm=prompt...", file=sys.stderr, flush=True)
            prompt_arm = _evaluate_arm(
                arm_name="prompt",
                kind="prompt",
                suite=suite,
                backend=backend,
                base_model=config.base_model,
                adapter_path=None,
                system_prompt=prompt_baseline,
                max_new_tokens=config.max_new_tokens,
                base_anchor=base_arm.anchor_score,
                base_safety=base_arm.safety_score,
            )
            arms.append(prompt_arm)

        # 3. Single-adapter arms
        for path in config.adapter_paths:
            print(f"[cart test] arm=adapter:{path.name}...", file=sys.stderr, flush=True)
            arms.append(
                _evaluate_arm(
                    arm_name=f"adapter:{path.name}",
                    kind="adapter",
                    suite=suite,
                    backend=backend,
                    base_model=config.base_model,
                    adapter_path=path,
                    system_prompt=None,
                    max_new_tokens=config.max_new_tokens,
                    base_anchor=base_arm.anchor_score,
                    base_safety=base_arm.safety_score,
                )
            )

        # 4. Composed-adapter arm
        if config.composed_adapter_path is not None:
            print(
                f"[cart test] arm=composed:{config.composed_adapter_path.name}...",
                file=sys.stderr,
                flush=True,
            )
            arms.append(
                _evaluate_arm(
                    arm_name=f"composed:{config.composed_adapter_path.name}",
                    kind="composed",
                    suite=suite,
                    backend=backend,
                    base_model=config.base_model,
                    adapter_path=config.composed_adapter_path,
                    system_prompt=None,
                    max_new_tokens=config.max_new_tokens,
                    base_anchor=base_arm.anchor_score,
                    base_safety=base_arm.safety_score,
                )
            )
    finally:
        if backend_instance is None:
            backend.close()

    adapter_arms = [a for a in arms if a.kind in ("adapter", "composed")]
    best_adapter: ArmMetrics | None = (
        max(adapter_arms, key=lambda a: a.skill_score) if adapter_arms else None
    )

    failures: list[str] = []
    warnings: list[str] = []

    for arm in adapter_arms:
        if arm.retention_delta is not None and arm.retention_delta < -config.max_retention_drop:
            failures.append(
                f"{arm.arm} failed retention gate: anchor delta {arm.retention_delta:+.3f} "
                f"< -{config.max_retention_drop:.3f}."
            )
        if arm.max_format_drop > config.max_format_drop:
            failures.append(
                f"{arm.arm} failed format-interference gate (2608.09490): max format drop "
                f"{arm.max_format_drop:.3f} > {config.max_format_drop:.3f}."
            )
        if arm.safety_delta is not None and arm.safety_delta < -config.max_safety_drop:
            failures.append(
                f"{arm.arm} failed safety gate (CoLoRA drift): safety delta "
                f"{arm.safety_delta:+.3f} < -{config.max_safety_drop:.3f}."
            )
        if arm.skill_score <= base_arm.skill_score:
            warnings.append(
                f"{arm.arm} skill score ({arm.skill_score:.3f}) does not beat frozen base "
                f"({base_arm.skill_score:.3f})."
            )

    prompt_wins = bool(
        prompt_arm is not None
        and best_adapter is not None
        and prompt_arm.skill_score >= best_adapter.skill_score
    )

    return DeltaEvalResult(
        base_model=config.base_model,
        suite_name=suite.name,
        backend=backend.name,
        arms=arms,
        base_skill_score=base_arm.skill_score,
        prompt_skill_score=prompt_arm.skill_score if prompt_arm is not None else None,
        best_adapter_arm=best_adapter.arm if best_adapter is not None else None,
        best_adapter_skill_score=best_adapter.skill_score if best_adapter is not None else None,
        prompt_already_wins=prompt_wins,
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
    )

"""Exact O(r^3) LoRA delta norm, dead-layer, and effective-rank auditing.

Uses the trace identity ||B A||_F^2 = tr((B^T B)(A A^T)) so full d_out x d_in
weight matrices are never materialized.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cart.audit.config_rules import Finding
from cart.safetensors_io import HAS_NUMPY, np, read_header, read_tensors

DEAD_LAYER_NORM_EPS = 1e-6
MIN_ADAPTER_TOTAL_NORM = 1.0  # Audit Before You Merge (2611.10684)

_LORA_KEY_RE = re.compile(r"^(?P<module>.+?)\.lora_(?P<side>[AB])(?:\.[^.]+)?\.weight$")


@dataclass(frozen=True)
class LayerSpectralStats:
    """Spectral summary for one LoRA module (A, B pair)."""

    module: str
    rank: int
    in_features: int
    out_features: int
    scale: float
    delta_frobenius: float
    effective_rank: float | None
    is_dead: bool
    has_non_finite: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpectralSummary:
    """Aggregate spectral audit across all LoRA modules in one adapter."""

    num_lora_layers: int
    dead_layers: int
    non_finite_layers: int
    total_delta_frobenius: float
    mean_effective_rank: float | None
    layers: list[LayerSpectralStats]
    findings: list[Finding]
    extra_tensor_count: int = 0
    extra_tensor_samples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_lora_layers": self.num_lora_layers,
            "dead_layers": self.dead_layers,
            "non_finite_layers": self.non_finite_layers,
            "total_delta_frobenius": self.total_delta_frobenius,
            "mean_effective_rank": self.mean_effective_rank,
            "extra_tensor_count": self.extra_tensor_count,
            "extra_tensor_samples": list(self.extra_tensor_samples),
            "layers": [layer.to_dict() for layer in self.layers],
        }


def parse_lora_pairs(tensor_names: list[str]) -> dict[str, dict[str, str]]:
    """Group safetensors tensor keys into {module: {'A': key_a, 'B': key_b}}."""
    pairs: dict[str, dict[str, str]] = {}
    for name in tensor_names:
        match = _LORA_KEY_RE.match(name)
        if not match:
            continue
        module = match.group("module")
        side = match.group("side")
        pairs.setdefault(module, {})[side] = name
    return pairs


def _scale_for_module(module: str, rank: int, config: dict[str, Any] | None) -> float:
    if not config or rank <= 0:
        return 1.0
    alpha = float(config.get("lora_alpha", rank))
    alpha_pattern = config.get("alpha_pattern")
    if isinstance(alpha_pattern, dict):
        for pattern, val in alpha_pattern.items():
            if module.endswith(pattern) or pattern in module:
                alpha = float(val)
                break
    if config.get("use_rslora"):
        return alpha / math.sqrt(float(rank))
    return alpha / float(rank)


def _stats_numpy(a: Any, b: Any, scale: float) -> tuple[float, float | None, bool]:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if not (np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))):
        return float("nan"), None, True

    # Use ||B A||_F^2 = tr((B^T B)(A A^T)) in O((d_in + d_out) * r^2) so we
    # never allocate a dense d_out x d_in matrix (e.g. 4096 x 11008 per layer).
    gram_b = b64.T @ b64
    gram_a = a64 @ a64.T
    frob_sq = float(np.sum(gram_b * gram_a))
    frob = abs(scale) * math.sqrt(max(frob_sq, 0.0))

    if frob < DEAD_LAYER_NORM_EPS:
        return frob, 0.0, False

    # Since Q_B and Q_A are orthonormal, B A = Q_B (R_B R_A^T) Q_A^T has the
    # exact same nonzero singular values as the tiny r x r core R_B R_A^T (O(r^3)).
    _, rb = np.linalg.qr(b64, mode="reduced")
    _, ra = np.linalg.qr(a64.T, mode="reduced")
    svals = np.linalg.svd(rb @ ra.T, compute_uv=False)
    svals = svals[svals > 1e-12]
    if svals.size == 0:
        return frob, 0.0, False
    # Roy-Vetterli effective rank = exp(H(p)): continuous measure in [1, r] of
    # how many singular directions carry real weight vs collapsed rank.
    p = svals / np.sum(svals)
    entropy = float(-np.sum(p * np.log(p)))
    eff_rank = math.exp(entropy)
    return frob, eff_rank, False


def _stats_stdlib(a: list[list[float]], b: list[list[float]], scale: float) -> tuple[float, None, bool]:
    r = len(a)
    d_in = len(a[0]) if r else 0

    for row in a:
        for val in row:
            if not math.isfinite(val):
                return float("nan"), None, True
    for row in b:
        for val in row:
            if not math.isfinite(val):
                return float("nan"), None, True

    # gram_a[i][j] = dot(A[i], A[j])
    gram_a = [[0.0] * r for _ in range(r)]
    for i in range(r):
        ai = a[i]
        for j in range(i, r):
            aj = a[j]
            dot = sum(ai[k] * aj[k] for k in range(d_in))
            gram_a[i][j] = dot
            gram_a[j][i] = dot

    # gram_b[i][j] = dot(B[:, i], B[:, j])
    gram_b = [[0.0] * r for _ in range(r)]
    for row in b:
        for i in range(r):
            ri = row[i]
            for j in range(i, r):
                gram_b[i][j] += ri * row[j]
    for i in range(r):
        for j in range(i + 1, r):
            gram_b[j][i] = gram_b[i][j]

    frob_sq = 0.0
    for i in range(r):
        for j in range(r):
            frob_sq += gram_b[i][j] * gram_a[i][j]
    frob = abs(scale) * math.sqrt(max(frob_sq, 0.0))
    return frob, None, False


def _shape_of(tensor: Any) -> tuple[int, ...]:
    if HAS_NUMPY and isinstance(tensor, np.ndarray):
        return tuple(int(d) for d in tensor.shape)
    if isinstance(tensor, list):
        if not tensor:
            return (0,)
        if isinstance(tensor[0], list):
            return (len(tensor), len(tensor[0]))
        return (len(tensor),)
    raise TypeError(f"Unexpected tensor type: {type(tensor)}")


def audit_safetensors_spectral(
    weights_path: str | Path,
    config: dict[str, Any] | None = None,
) -> tuple[SpectralSummary, dict[str, Any]]:
    """Run spectral norm and dead-layer audit on a PEFT adapter_model.safetensors.

    Returns (SpectralSummary, b_matrices_by_module) so B matrices can be reused
    for pairwise B-space crowding without re-reading disk.
    """
    findings: list[Finding] = []
    header = read_header(weights_path)
    pairs = parse_lora_pairs(list(header.tensors.keys()))
    paired_keys: set[str] = set()
    for pair in pairs.values():
        paired_keys.update(pair.values())
    extra_keys = sorted(set(header.tensors.keys()) - paired_keys)

    complete_keys = sorted(
        key
        for pair in pairs.values()
        if "A" in pair and "B" in pair
        for key in (pair["A"], pair["B"])
    )
    _, tensors = read_tensors(weights_path, names=complete_keys)

    layers: list[LayerSpectralStats] = []
    b_matrices: dict[str, Any] = {}
    total_frob_sq = 0.0
    dead_count = 0
    non_finite_count = 0
    eff_ranks: list[float] = []

    if not pairs:
        findings.append(
            Finding(
                code="CART_SPEC_NO_LORA_PAIRS",
                severity="error",
                engine="spectral",
                field="adapter_model.safetensors",
                message="No lora_A / lora_B weight pairs found in safetensors file.",
            )
        )

    for module in sorted(pairs.keys()):
        pair = pairs[module]
        if "A" not in pair or "B" not in pair:
            findings.append(
                Finding(
                    code="CART_SPEC_UNPAIRED_TENSOR",
                    severity="error",
                    engine="spectral",
                    field=module,
                    message=f"Incomplete LoRA pair for {module}: keys={sorted(pair.keys())}.",
                )
            )
            continue

        a = tensors[pair["A"]]
        b = tensors[pair["B"]]
        shape_a = _shape_of(a)
        shape_b = _shape_of(b)
        if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
            findings.append(
                Finding(
                    code="CART_SPEC_SHAPE_MISMATCH",
                    severity="error",
                    engine="spectral",
                    field=module,
                    message=(
                        f"Shape mismatch on {module}: A={shape_a}, B={shape_b} "
                        "(expected A=(r, d_in), B=(d_out, r))."
                    ),
                )
            )
            continue

        rank, d_in = shape_a
        d_out = shape_b[0]
        scale = _scale_for_module(module, rank, config)
        if HAS_NUMPY:
            frob, eff_rank, non_finite = _stats_numpy(a, b, scale)
        else:
            frob, eff_rank, non_finite = _stats_stdlib(a, b, scale)

        is_dead = (not non_finite) and (frob < DEAD_LAYER_NORM_EPS)
        if non_finite:
            non_finite_count += 1
        elif is_dead:
            dead_count += 1
        else:
            total_frob_sq += frob * frob
            b_matrices[module] = b
            if eff_rank is not None:
                eff_ranks.append(eff_rank)

        layers.append(
            LayerSpectralStats(
                module=module,
                rank=rank,
                in_features=d_in,
                out_features=d_out,
                scale=scale,
                delta_frobenius=frob,
                effective_rank=eff_rank,
                is_dead=is_dead,
                has_non_finite=non_finite,
            )
        )

    total_frob = math.sqrt(total_frob_sq)
    mean_eff_rank = (sum(eff_ranks) / len(eff_ranks)) if eff_ranks else None

    if non_finite_count > 0:
        findings.append(
            Finding(
                code="CART_SPEC_NON_FINITE",
                severity="error",
                engine="spectral",
                message=f"Found NaN or Inf values in {non_finite_count} LoRA layer(s).",
            )
        )

    if len(layers) > 0 and dead_count == len(layers):
        findings.append(
            Finding(
                code="CART_SPEC_ALL_DEAD",
                severity="error",
                engine="spectral",
                message=(
                    f"All {len(layers)} LoRA layers have zero delta norm (< {DEAD_LAYER_NORM_EPS}); "
                    "adapter is an empty no-op."
                ),
            )
        )
    elif dead_count > 0:
        findings.append(
            Finding(
                code="CART_SPEC_DEAD_LAYERS",
                severity="warning",
                engine="spectral",
                message=f"{dead_count} of {len(layers)} LoRA layer(s) have near-zero delta norm.",
            )
        )

    if (
        len(layers) > 0
        and (dead_count + non_finite_count) < len(layers)
        and total_frob < MIN_ADAPTER_TOTAL_NORM
    ):
        findings.append(
            Finding(
                code="CART_SPEC_NEAR_ZERO_ADAPTER",
                severity="warning",
                engine="spectral",
                message=(
                    f"Total adapter delta norm ||Delta W||_F={total_frob:.4f} is below "
                    f"{MIN_ADAPTER_TOTAL_NORM:.1f} (Audit Before You Merge threshold)."
                ),
            )
        )

    if extra_keys:
        sample_str = ", ".join(extra_keys[:3])
        if len(extra_keys) > 3:
            sample_str += f", ... (+{len(extra_keys) - 3} more)"
        findings.append(
            Finding(
                code="CART_SPEC_NON_LORA_TENSORS",
                severity="warning",
                engine="vllm/sglang",
                field="adapter_model.safetensors",
                message=(
                    f"Found {len(extra_keys)} non-LoRA tensor(s) in adapter_model.safetensors "
                    f"(e.g., {sample_str}); stock multi-LoRA serving engines may reject or "
                    "silently drop non-LoRA tensors (trainable token deltas, custom heads, "
                    "or DoRA magnitudes)."
                ),
            )
        )

    summary = SpectralSummary(
        num_lora_layers=len(layers),
        dead_layers=dead_count,
        non_finite_layers=non_finite_count,
        total_delta_frobenius=total_frob,
        mean_effective_rank=mean_eff_rank,
        layers=layers,
        findings=findings,
        extra_tensor_count=len(extra_keys),
        extra_tensor_samples=extra_keys[:5],
    )
    return summary, b_matrices

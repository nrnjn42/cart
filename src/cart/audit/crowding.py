"""Pairwise B-space crowding diagnostic (Crowded in B-Space / Pico, arXiv:2604.16826).

Measures Grassmannian subspace affinity, top principal-angle cosine, and excess
crowding over a random subspace baseline between LoRA output matrices B_i and B_j:
    crowding(B_i, B_j)       = ||Q_i^T Q_j||_F^2 / min(r_i, r_j)   in [0, 1]
    max_principal_cos(B_i,j) = sigma_1(Q_i^T Q_j)                  in [0, 1]
    random_baseline          = max(r_i, r_j) / d_out
    excess_ratio             = crowding / random_baseline
where Q_i, Q_j have orthonormal columns spanning col(B_i) and col(B_j).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cart.audit.config_rules import Finding
from cart.safetensors_io import HAS_NUMPY, np

CROWDING_WARN_MEAN = 0.35
CROWDING_WARN_MAX_COS = 0.70
CROWDING_WARN_EXCESS = 3.0


@dataclass(frozen=True)
class CrowdingPairResult:
    """Pairwise B-space crowding summary between two adapters."""

    adapter_a: str
    adapter_b: str
    shared_layers: int
    mean_crowding: float
    max_crowding: float
    most_crowded_layer: str | None
    max_principal_cos: float
    mean_excess_ratio: float
    max_excess_ratio: float
    findings: list[Finding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_a": self.adapter_a,
            "adapter_b": self.adapter_b,
            "shared_layers": self.shared_layers,
            "mean_crowding": self.mean_crowding,
            "max_crowding": self.max_crowding,
            "most_crowded_layer": self.most_crowded_layer,
            "max_principal_cos": self.max_principal_cos,
            "mean_excess_ratio": self.mean_excess_ratio,
            "max_excess_ratio": self.max_excess_ratio,
            "findings": [f.to_dict() for f in self.findings],
        }


def _orthonormal_basis_numpy(b: Any) -> Any:
    mat = np.asarray(b, dtype=np.float64)
    q, r = np.linalg.qr(mat, mode="reduced")
    # Drop rank-deficient QR columns (|R_ii| <= 1e-10) so zero/dead directions
    # do not inject arbitrary numerical-noise vectors into the subspace basis.
    diag = np.abs(np.diag(r))
    keep = diag > 1e-10
    if not np.any(keep):
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    return q[:, keep]


def _orthonormal_basis_stdlib(b: list[list[float]]) -> list[list[float]]:
    """Modified Gram-Schmidt returning list of unit column vectors (shape k x d_out)."""
    if not b:
        return []
    d_out = len(b)
    r = len(b[0])
    basis: list[list[float]] = []
    for col_idx in range(r):
        v = [b[row][col_idx] for row in range(d_out)]
        for u in basis:
            proj = sum(v[k] * u[k] for k in range(d_out))
            for k in range(d_out):
                v[k] -= proj * u[k]
        norm = math.sqrt(sum(val * val for val in v))
        if norm > 1e-10:
            basis.append([val / norm for val in v])
    return basis


def _power_iteration_top_sigma(m: list[list[float]], iters: int = 30) -> float:
    """Estimate largest singular value sigma_1(M) in pure Python via power iteration."""
    rows = len(m)
    cols = len(m[0]) if rows else 0
    if rows == 0 or cols == 0:
        return 0.0
    # Start with a deterministic non-zero vector
    v = [1.0 / math.sqrt(cols)] * cols
    sigma = 0.0
    for _ in range(iters):
        # u = M v
        u = [sum(m[i][j] * v[j] for j in range(cols)) for i in range(rows)]
        u_norm = math.sqrt(sum(x * x for x in u))
        if u_norm < 1e-12:
            return 0.0
        u = [x / u_norm for x in u]
        # v = M^T u
        v = [sum(m[i][j] * u[i] for i in range(rows)) for j in range(cols)]
        v_norm = math.sqrt(sum(x * x for x in v))
        if v_norm < 1e-12:
            return 0.0
        sigma = v_norm
        v = [x / v_norm for x in v]
    return max(0.0, min(1.0, sigma))


def _layer_crowding_metrics(b1: Any, b2: Any) -> tuple[float, float, float] | None:
    """Return (crowding, top_principal_cos, excess_ratio) for one shared layer."""
    if HAS_NUMPY:
        q1 = _orthonormal_basis_numpy(b1)
        q2 = _orthonormal_basis_numpy(b2)
        if q1.shape[0] != q2.shape[0]:
            return None
        d_out = int(q1.shape[0])
        r1, r2 = int(q1.shape[1]), int(q2.shape[1])
        min_r = min(r1, r2)
        if min_r == 0 or d_out == 0:
            return 0.0, 0.0, 0.0
        overlap = q1.T @ q2
        svals = np.linalg.svd(overlap, compute_uv=False)
        crowding = max(0.0, min(1.0, float(np.sum(svals * svals)) / float(min_r)))
        top_cos = max(0.0, min(1.0, float(svals[0]))) if svals.size else 0.0
        # Haar-random subspaces have E[||Q_i^T Q_j||_F^2] = r_i * r_j / d_out;
        # dividing by min(r_i, r_j) gives the random baseline max(r_i, r_j) / d_out.
        expected_random = max(r1, r2) / float(d_out)
        excess = crowding / expected_random if expected_random > 0 else 0.0
        return crowding, top_cos, excess

    q1 = _orthonormal_basis_stdlib(b1)
    q2 = _orthonormal_basis_stdlib(b2)
    if not q1 or not q2:
        return 0.0, 0.0, 0.0
    d_out = len(q1[0])
    if d_out != len(q2[0]):
        return None
    r1, r2 = len(q1), len(q2)
    min_r = min(r1, r2)
    m = [[sum(u[k] * v[k] for k in range(d_out)) for v in q2] for u in q1]
    frob_sq = sum(val * val for row in m for val in row)
    crowding = max(0.0, min(1.0, frob_sq / float(min_r)))
    top_cos = _power_iteration_top_sigma(m)
    expected_random = max(r1, r2) / float(d_out)
    excess = crowding / expected_random if expected_random > 0 else 0.0
    return crowding, top_cos, excess


def compute_b_space_crowding(
    name_a: str,
    b_mats_a: dict[str, Any],
    name_b: str,
    b_mats_b: dict[str, Any],
) -> CrowdingPairResult:
    """Compute pairwise B-space subspace overlap across shared LoRA layers."""
    shared = sorted(set(b_mats_a.keys()) & set(b_mats_b.keys()))
    layer_metrics: list[tuple[str, float, float, float]] = []
    findings: list[Finding] = []

    for module in shared:
        res = _layer_crowding_metrics(b_mats_a[module], b_mats_b[module])
        if res is None:
            findings.append(
                Finding(
                    code="CART_CROWD_DIM_MISMATCH",
                    severity="error",
                    engine="compose",
                    field=module,
                    message=(
                        f"Output dimension mismatch on shared module {module} between "
                        f"{name_a} and {name_b}; adapters cannot be merged."
                    ),
                )
            )
            continue
        crowding, top_cos, excess = res
        layer_metrics.append((module, crowding, top_cos, excess))

    if not layer_metrics:
        return CrowdingPairResult(
            adapter_a=name_a,
            adapter_b=name_b,
            shared_layers=0,
            mean_crowding=0.0,
            max_crowding=0.0,
            most_crowded_layer=None,
            max_principal_cos=0.0,
            mean_excess_ratio=0.0,
            max_excess_ratio=0.0,
            findings=findings,
        )

    n = len(layer_metrics)
    mean_score = sum(item[1] for item in layer_metrics) / n
    most_crowded_item = max(layer_metrics, key=lambda item: item[1])
    most_crowded_layer, max_score = most_crowded_item[0], most_crowded_item[1]
    max_cos = max(item[2] for item in layer_metrics)
    mean_excess = sum(item[3] for item in layer_metrics) / n
    max_excess = max(item[3] for item in layer_metrics)

    if (
        mean_score >= CROWDING_WARN_MEAN
        or max_cos >= CROWDING_WARN_MAX_COS
        or mean_excess >= CROWDING_WARN_EXCESS
    ):
        findings.append(
            Finding(
                code="CART_CROWD_HIGH_OVERLAP",
                severity="warning",
                engine="compose",
                field=most_crowded_layer,
                message=(
                    f"High B-space crowding between {name_a} and {name_b} "
                    f"(mean={mean_score:.3f}, max_cos={max_cos:.3f}, "
                    f"excess={mean_excess:.1f}x random; peak {most_crowded_layer}). "
                    "Naive sum or TIES may degrade; prefer Pico or READ composition."
                ),
            )
        )

    return CrowdingPairResult(
        adapter_a=name_a,
        adapter_b=name_b,
        shared_layers=n,
        mean_crowding=mean_score,
        max_crowding=max_score,
        most_crowded_layer=most_crowded_layer,
        max_principal_cos=max_cos,
        mean_excess_ratio=mean_excess,
        max_excess_ratio=max_excess,
        findings=findings,
    )

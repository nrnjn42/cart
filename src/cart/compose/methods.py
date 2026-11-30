"""2026 LoRA adapter composition engine (Pico, linear Task Arithmetic, TIES).

All methods run natively on macOS CPU/NumPy and emit a standard Hugging Face
PEFT adapter (`adapter_model.safetensors` + `adapter_config.json`) plus a
reproducible `adapter.lock.json` manifest.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from cart.audit.provenance import collect_provenance
from cart.audit.runner import audit_adapters, disambiguate_adapter_names
from cart.audit.spectral import parse_lora_pairs
from cart.safetensors_io import HAS_NUMPY, np, read_header, read_tensors, write_safetensors

ComposeMethod = Literal["pico", "pgsb", "read", "ties", "dare_ties", "linear"]
SUPPORTED_METHODS: tuple[ComposeMethod, ...] = (
    "pico",
    "pgsb",
    "read",
    "ties",
    "dare_ties",
    "linear",
)
IMPLEMENTED_METHODS: tuple[ComposeMethod, ...] = ("pico", "linear", "ties")


@dataclass(frozen=True)
class ComposeSpec:
    """Declarative specification for composing 2..k PEFT LoRA adapters."""

    adapter_paths: list[Path]
    method: ComposeMethod = "pico"
    weights: list[float] = field(default_factory=list)
    output_dir: Path = Path("composed_adapter")
    target_rank: int | None = None
    pico_beta: float = 1.0
    ties_density: float = 0.5
    normalize_norms: bool = False
    audit_before_merge: bool = True
    output_dtype: str = "BF16"


@dataclass(frozen=True)
class ComposeReport:
    """Structured diagnostic summary emitted after composing LoRA adapters."""

    method: str
    output_dir: str
    base_model: str | None
    target_rank: int
    source_adapters: list[str]
    weights_used: list[float]
    merged_layers: int
    carryover_layers: int
    mean_energy_retained: float
    mean_source_cosines: dict[str, float]
    mean_crowded_dirs_damped: float
    output_total_frobenius: float
    lockfile_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def format_text(self) -> str:
        cos_str = ", ".join(f"{k}={v:.3f}" for k, v in self.mean_source_cosines.items())
        lines = [
            f"[COMPOSED] method={self.method} | out={self.output_dir} | r={self.target_rank}",
            (
                f"  base={self.base_model} | merged_layers={self.merged_layers} "
                f"(carryover={self.carryover_layers}) | ||dW||_F={self.output_total_frobenius:.3f}"
            ),
            (
                f"  svd_energy_retained={self.mean_energy_retained * 100:.2f}% | "
                f"source_alignment: {cos_str}"
            ),
        ]
        if self.method == "pico":
            lines.append(
                f"  pico_beta_damped_dirs_per_layer={self.mean_crowded_dirs_damped:.2f}"
            )
        if self.lockfile_path:
            lines.append(f"  lockfile={self.lockfile_path}")
        return "\n".join(lines)


def _require_numpy() -> None:
    if not HAS_NUMPY:
        raise RuntimeError(
            "NumPy is required for `cart compose`. Install with: uv pip install -e ."
        )


def _scale_for_layer(module: str, rank: int, config: dict[str, Any] | None) -> float:
    if not config or rank <= 0:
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


def _exact_lowrank_compress(
    b_cat: Any,
    a_cat: Any,
    target_rank: int,
) -> tuple[Any, Any, float]:
    """Compress B_cat @ A_cat to rank <= target_rank via exact O((d_out+d_in)R^2) QR-SVD.

    Returns (B_out, A_out, energy_retained_fraction) with B_out @ A_out == truncated SVD.
    """
    qb, rb = np.linalg.qr(b_cat, mode="reduced")
    qa, ra = np.linalg.qr(a_cat.T, mode="reduced")
    core = rb @ ra.T
    u, s, vt = np.linalg.svd(core, full_matrices=False)

    total_energy = float(np.sum(s * s))
    k = min(target_rank, int(s.size))
    s_k = s[:k]
    kept_energy = float(np.sum(s_k * s_k))
    retention = (kept_energy / total_energy) if total_energy > 1e-24 else 1.0

    # Split singular values symmetrically via sqrt(s_k) to balance B and A magnitudes
    # for BF16/F16 dynamic range; pad to uniform target_rank so vLLM/SGLang need no rank_pattern.
    sqrt_s = np.sqrt(np.maximum(s_k, 0.0))
    b_out = (qb @ u[:, :k]) * sqrt_s[None, :]
    a_out = sqrt_s[:, None] * (vt[:k, :] @ qa.T)

    if k < target_rank:
        pad = target_rank - k
        b_out = np.pad(b_out, ((0, 0), (0, pad)), mode="constant")
        a_out = np.pad(a_out, ((0, pad), (0, 0)), mode="constant")
    return b_out, a_out, retention


def _randomized_svd_compress(
    dense: Any,
    target_rank: int,
    *,
    oversample: int = 8,
    n_iter: int = 2,
    seed: int = 0,
) -> tuple[Any, Any, float]:
    """Fast deterministic randomized SVD to factor a dense layer into (B_out, A_out)."""
    d_out, d_in = dense.shape
    min_dim = min(d_out, d_in)
    total_energy = float(np.sum(dense * dense))
    if total_energy <= 1e-24:
        return (
            np.zeros((d_out, target_rank), dtype=np.float64),
            np.zeros((target_rank, d_in), dtype=np.float64),
            1.0,
        )

    k_sub = min(target_rank + oversample, min_dim)
    if k_sub >= min_dim:
        u, s, vt = np.linalg.svd(dense, full_matrices=False)
    else:
        rng = np.random.default_rng(seed)
        omega = rng.standard_normal((d_in, k_sub)).astype(dense.dtype, copy=False)
        y = dense @ omega
        q, _ = np.linalg.qr(y, mode="reduced")
        for _ in range(n_iter):
            z = dense.T @ q
            qz, _ = np.linalg.qr(z, mode="reduced")
            y = dense @ qz
            q, _ = np.linalg.qr(y, mode="reduced")
        b_proj = (q.T @ dense).astype(np.float64, copy=False)
        ub, s, vt = np.linalg.svd(b_proj, full_matrices=False)
        u = q.astype(np.float64, copy=False) @ ub

    k = min(target_rank, int(s.size))
    s_k = s[:k]
    kept_energy = float(np.sum(s_k * s_k))
    retention = min(1.0, kept_energy / total_energy)

    sqrt_s = np.sqrt(np.maximum(s_k, 0.0))
    b_out = u[:, :k] * sqrt_s[None, :]
    a_out = sqrt_s[:, None] * vt[:k, :]
    if k < target_rank:
        pad = target_rank - k
        b_out = np.pad(b_out, ((0, 0), (0, pad)), mode="constant")
        a_out = np.pad(a_out, ((0, pad), (0, 0)), mode="constant")
    return b_out, a_out, retention


def _factor_frobenius(b: Any, a: Any) -> float:
    gb = b.T @ b
    ga = a @ a.T
    return math.sqrt(max(float(np.sum(gb * ga)), 0.0))


def _factor_cosine(b1: Any, a1: Any, b2: Any, a2: Any) -> float:
    """Exact cosine similarity <B1 A1, B2 A2>_F / (||B1 A1||_F ||B2 A2||_F) in O(r^2 d)."""
    n1 = _factor_frobenius(b1, a1)
    n2 = _factor_frobenius(b2, a2)
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    # tr((B1 A1)^T (B2 A2)) = tr((B1^T B2)(A2 A1^T)) = sum((B1^T B2) * (A1 A2^T))
    inner = float(np.sum((b1.T @ b2) * (a1 @ a2.T)))
    return max(-1.0, min(1.0, inner / (n1 * n2)))


def _pico_calibrate_b_matrices(
    b_list: list[Any],
    *,
    beta: float = 1.0,
) -> tuple[list[Any], int]:
    """Data-free Pico B-space calibration (Crowded in B-Space, arXiv:2604.16826).

    Orthonormalizes each adapter's B_i into Q_i, stacks [Q_1, ..., Q_K], finds
    shared output directions with singular value sigma_j > 1.0, and downscales
    those crowded directions by 1 / sigma_j^beta before restoring each B_i norm.

    Returns (calibrated_b_list, num_crowded_directions_damped).
    """
    q_list = []
    for b in b_list:
        q, r = np.linalg.qr(b, mode="reduced")
        keep = np.abs(np.diag(r)) > 1e-10
        if np.any(keep):
            q_list.append(q[:, keep])

    if len(q_list) < 2:
        return b_list, 0

    q_stack = np.concatenate(q_list, axis=1)
    u_shared, s_shared, _ = np.linalg.svd(q_stack, full_matrices=False)

    # Mutually orthogonal Q_i yield sigma_j == 1.0; directions shared across adapters
    # produce sigma_j > 1.0, so damping by 1/sigma_j^beta reduces B-space interference.
    crowded_mask = s_shared > 1.0 + 1e-6
    num_damped = int(np.sum(crowded_mask))
    if num_damped == 0 or beta <= 0.0:
        return b_list, 0

    u_crowd = u_shared[:, crowded_mask]
    s_crowd = s_shared[crowded_mask]
    damp = 1.0 / np.power(s_crowd, beta)  # in (0, 1)
    suppress = 1.0 - damp  # amount to subtract along crowded directions

    calibrated: list[Any] = []
    for b in b_list:
        orig_norm = float(np.linalg.norm(b))
        if orig_norm <= 1e-12:
            calibrated.append(b)
            continue
        proj = u_crowd.T @ b  # (m, r_i)
        b_cal = b - u_crowd @ (suppress[:, None] * proj)
        new_norm = float(np.linalg.norm(b_cal))
        # Restore each adapter's Frobenius norm so damping redirects energy into
        # uncrowded directions without weakening heavily overlapping adapters.
        if new_norm > 1e-12:
            b_cal = b_cal * (orig_norm / new_norm)
        calibrated.append(b_cal)
    return calibrated, num_damped


def _ties_merge_layer(
    b_scaled_list: list[Any],
    a_list: list[Any],
    weights: list[float],
    *,
    density: float,
    target_rank: int,
) -> tuple[Any, Any, float]:
    """TIES-Merging (trim -> elect sign -> disjoint merge) in float32, then r-SVD."""
    # Element-wise magnitude trimming and sign election have no exact factored form in
    # low-rank space, so TIES materializes float32 deltas and refactors via deterministic r-SVD.
    deltas = []
    for b_s, a, w in zip(b_scaled_list, a_list, weights):
        dw = (
            np.asarray(b_s, dtype=np.float32) * np.float32(w)
        ) @ np.asarray(a, dtype=np.float32)
        if 0.0 < density < 1.0:
            abs_flat = np.abs(dw).ravel()
            k_idx = min(abs_flat.size - 1, max(0, int((1.0 - density) * abs_flat.size)))
            thresh = float(np.partition(abs_flat, k_idx)[k_idx])
            dw = np.where(np.abs(dw) >= thresh, dw, np.float32(0.0))
        deltas.append(dw)

    stacked = np.stack(deltas, axis=0)  # (K, d_out, d_in) float32
    elected_sign = np.sign(np.sum(stacked, axis=0))
    agree = (np.sign(stacked) == elected_sign[None, :, :]) & (stacked != 0.0)
    agree_count = np.sum(agree, axis=0, dtype=np.float32)
    merged = np.sum(np.where(agree, stacked, np.float32(0.0)), axis=0) / np.maximum(
        agree_count, np.float32(1.0)
    )
    return _randomized_svd_compress(merged, target_rank)


def compose_adapters(spec: ComposeSpec) -> ComposeReport:
    """Compose 2..k PEFT LoRA adapters into one locked PEFT adapter."""
    _require_numpy()
    if len(spec.adapter_paths) < 2:
        raise ValueError("compose_adapters requires at least 2 adapter paths.")
    if spec.method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported compose method {spec.method!r}; choose from {SUPPORTED_METHODS}."
        )
    if spec.method not in IMPLEMENTED_METHODS:
        raise NotImplementedError(
            f"Method {spec.method!r} is planned for v0.2; implemented today: {IMPLEMENTED_METHODS}."
        )
    if spec.target_rank is not None and (
        isinstance(spec.target_rank, bool) or spec.target_rank <= 0
    ):
        raise ValueError(f"target_rank must be a positive integer, got {spec.target_rank!r}.")
    if not (0.0 < spec.ties_density <= 1.0):
        raise ValueError(f"ties_density must be in (0, 1], got {spec.ties_density!r}.")

    if spec.audit_before_merge:
        pre_report = audit_adapters(spec.adapter_paths)
        if pre_report.total_errors > 0:
            error_msgs = (
                [
                    f"{f.code}: {f.message}"
                    for a in pre_report.adapters
                    for f in a.findings
                    if f.severity == "error"
                ]
                + [
                    f"{f.code}: {f.message}"
                    for c in pre_report.crowding
                    for f in c.findings
                    if f.severity == "error"
                ]
                + [
                    f"{f.code}: {f.message}"
                    for f in pre_report.stack_findings
                    if f.severity == "error"
                ]
            )
            raise ValueError(
                "Pre-merge audit failed with error(s); fix or pass audit_before_merge=False:\n  - "
                + "\n  - ".join(error_msgs)
            )

    k_adapters = len(spec.adapter_paths)
    if spec.weights:
        if len(spec.weights) != k_adapters:
            raise ValueError(
                f"Expected {k_adapters} weights matching adapter count, got {len(spec.weights)}."
            )
        weights = [float(w) for w in spec.weights]
    else:
        weights = [1.0 / k_adapters] * k_adapters

    adapter_names = disambiguate_adapter_names(spec.adapter_paths)
    configs: list[dict[str, Any]] = []
    pairs_by_adapter: list[dict[str, dict[str, str]]] = []
    tensors_by_adapter: list[dict[str, Any]] = []
    max_rank_seen = 1

    for path in spec.adapter_paths:
        prov = collect_provenance(path)
        if prov.config is None or prov.weights_path is None:
            raise ValueError(f"Adapter at {path} is missing config or safetensors weights.")
        header = read_header(prov.weights_path)
        pairs = parse_lora_pairs(list(header.tensors.keys()))
        paired_keys = [v for p in pairs.values() for v in p.values()]
        _, tensors = read_tensors(prov.weights_path, names=paired_keys)

        configs.append(prov.config)
        pairs_by_adapter.append(pairs)
        tensors_by_adapter.append(tensors)
        cfg_r = int(prov.config.get("r") or 1)
        max_rank_seen = max(max_rank_seen, cfg_r)

    target_rank = spec.target_rank if spec.target_rank is not None else max_rank_seen

    # Rescale every adapter to the stack's median Frobenius norm so high-norm LoRAs
    # cannot drown out quieter skills while keeping total perturbation scale typical.
    norm_scales = [1.0] * k_adapters
    if spec.normalize_norms:
        adapter_norms: list[float] = []
        for idx in range(k_adapters):
            frob_sq = 0.0
            for mod, pair in pairs_by_adapter[idx].items():
                if "A" in pair and "B" in pair:
                    a = np.asarray(tensors_by_adapter[idx][pair["A"]], dtype=np.float64)
                    b = np.asarray(tensors_by_adapter[idx][pair["B"]], dtype=np.float64)
                    s = _scale_for_layer(mod, int(a.shape[0]), configs[idx])
                    f = s * _factor_frobenius(b, a)
                    frob_sq += f * f
            adapter_norms.append(math.sqrt(frob_sq))
        positive = [n for n in adapter_norms if n > 1e-12]
        if positive:
            median_norm = float(np.median(positive))
            norm_scales = [
                (median_norm / n) if n > 1e-12 else 1.0 for n in adapter_norms
            ]

    all_modules = sorted({mod for p in pairs_by_adapter for mod in p})
    out_tensors: dict[str, Any] = {}
    out_target_modules: set[str] = set()

    merged_layers = 0
    carryover_layers = 0
    retentions: list[float] = []
    damped_counts: list[int] = []
    source_cos_acc: dict[str, list[float]] = {name: [] for name in adapter_names}
    total_out_frob_sq = 0.0

    for mod in all_modules:
        active_indices: list[int] = []
        a_list: list[Any] = []
        b_scaled_list: list[Any] = []
        w_active: list[float] = []

        for idx in range(k_adapters):
            pair = pairs_by_adapter[idx].get(mod)
            if not pair or "A" not in pair or "B" not in pair:
                continue
            a = np.asarray(tensors_by_adapter[idx][pair["A"]], dtype=np.float64)
            b = np.asarray(tensors_by_adapter[idx][pair["B"]], dtype=np.float64)
            scale = _scale_for_layer(mod, int(a.shape[0]), configs[idx]) * norm_scales[idx]
            active_indices.append(idx)
            a_list.append(a)
            b_scaled_list.append(b * scale)
            w_active.append(weights[idx])

        if not active_indices:
            continue

        if len(active_indices) == 1:
            carryover_layers += 1
            b_cat = w_active[0] * b_scaled_list[0]
            a_cat = a_list[0]
            b_out, a_out, retention = _exact_lowrank_compress(b_cat, a_cat, target_rank)
        else:
            merged_layers += 1
            if spec.method == "linear":
                b_cat = np.concatenate(
                    [w * b_s for w, b_s in zip(w_active, b_scaled_list)], axis=1
                )
                a_cat = np.concatenate(a_list, axis=0)
                b_out, a_out, retention = _exact_lowrank_compress(b_cat, a_cat, target_rank)
            elif spec.method == "pico":
                b_cal_list, num_damped = _pico_calibrate_b_matrices(
                    b_scaled_list, beta=spec.pico_beta
                )
                damped_counts.append(num_damped)
                b_cat = np.concatenate(
                    [w * b_c for w, b_c in zip(w_active, b_cal_list)], axis=1
                )
                a_cat = np.concatenate(a_list, axis=0)
                b_out, a_out, retention = _exact_lowrank_compress(b_cat, a_cat, target_rank)
            elif spec.method == "ties":
                b_out, a_out, retention = _ties_merge_layer(
                    b_scaled_list,
                    a_list,
                    w_active,
                    density=spec.ties_density,
                    target_rank=target_rank,
                )
            else:  # pragma: no cover
                raise NotImplementedError(spec.method)

        retentions.append(retention)
        out_frob = _factor_frobenius(b_out, a_out)
        total_out_frob_sq += out_frob * out_frob

        for pos, idx in enumerate(active_indices):
            cos_val = _factor_cosine(b_out, a_out, b_scaled_list[pos], a_list[pos])
            source_cos_acc[adapter_names[idx]].append(cos_val)

        out_tensors[f"{mod}.lora_A.weight"] = a_out.astype(np.float32)
        out_tensors[f"{mod}.lora_B.weight"] = b_out.astype(np.float32)
        # Track short suffix module name (e.g., q_proj) for PEFT target_modules
        out_target_modules.add(mod.split(".")[-1])

    out_dir = Path(spec.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        out_dir / "adapter_model.safetensors",
        out_tensors,
        dtype=spec.output_dtype,
        metadata={
            "format": "pt",
            "cart_compose_method": spec.method,
            "cart_source_adapters": ",".join(adapter_names),
            "cart_weights": ",".join(f"{w:.6g}" for w in weights),
            "cart_normalize_norms": str(spec.normalize_norms).lower(),
        },
    )

    base_model = configs[0].get("base_model_name_or_path")
    base_rev = configs[0].get("revision") or configs[0].get("base_model_revision")
    # Set lora_alpha = target_rank so alpha/r == 1.0 (scaling is already folded into B and A).
    # Keep composition provenance in safetensors __metadata__ and adapter.lock.json so PEFT
    # loads adapter_config.json without unexpected-keyword warnings.
    out_config: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": target_rank,
        "lora_alpha": target_rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(out_target_modules),
        "task_type": configs[0].get("task_type", "CAUSAL_LM"),
    }
    if base_rev:
        out_config["revision"] = base_rev
    (out_dir / "adapter_config.json").write_text(
        json.dumps(out_config, indent=2) + "\n", encoding="utf-8"
    )

    # Emit lockfile for the composed output adapter
    lock_path = out_dir / "adapter.lock.json"
    out_audit = audit_adapters([out_dir])
    out_audit.to_lockfile().write(lock_path)

    mean_cos = {
        name: round(sum(vals) / len(vals), 4) if vals else 0.0
        for name, vals in source_cos_acc.items()
    }
    mean_ret = (sum(retentions) / len(retentions)) if retentions else 1.0
    mean_damped = (sum(damped_counts) / len(damped_counts)) if damped_counts else 0.0

    return ComposeReport(
        method=spec.method,
        output_dir=str(out_dir),
        base_model=base_model,
        target_rank=target_rank,
        source_adapters=adapter_names,
        weights_used=weights,
        merged_layers=merged_layers,
        carryover_layers=carryover_layers,
        mean_energy_retained=round(mean_ret, 6),
        mean_source_cosines=mean_cos,
        mean_crowded_dirs_damped=round(mean_damped, 2),
        output_total_frobenius=round(math.sqrt(total_out_frob_sq), 4),
        lockfile_path=str(lock_path),
    )

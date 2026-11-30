"""Batch scanner: audit public Hugging Face LoRAs into a clean output folder.

Writes three files into `--out-dir`:
  - `summary.md`        Compact table of findings, layouts, and top crowded pairs.
  - `raw.json`          Full structured audit metrics.
  - `adapter.lock.json` Content-addressed lockfile for audited adapters.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cart.audit.config_rules import Finding
from cart.audit.crowding import compute_b_space_crowding
from cart.audit.hf_fetch import discover_peft_repos, fetch_hf_adapter
from cart.audit.runner import audit_adapters
from cart.audit.spectral import audit_safetensors_spectral


def classify_repo_layout(siblings: tuple[str, ...]) -> str:
    """Classify a Hub repository's adapter weight file layout."""
    if "adapter_model.safetensors" in siblings:
        return "root_safetensors"
    if "adapter_model.bin" in siblings:
        return "pickle_only"
    if any(s.endswith(("/adapter_model.safetensors", "/adapter_config.json")) for s in siblings):
        return "nested_multilora"
    if any(s.endswith(".gguf") for s in siblings):
        return "gguf_mistagged"
    return "missing_weights"


def scan_base_model(
    base_model: str,
    *,
    limit: int,
    spectral_limit: int,
    max_weights_mb: float,
    cache_dir: Path,
    only_root_safetensors: bool = False,
) -> tuple[dict[str, Any], list[Path]]:
    discover_cap = limit * 6 if only_root_safetensors else limit
    print(f"\n=== Discovering candidates for {base_model} (target={limit}) ===", flush=True)
    repos = discover_peft_repos(base_model, limit=discover_cap)
    print(f"Found {len(repos)} Hub candidates.", flush=True)

    adapter_records: list[dict[str, Any]] = []
    audited_local_dirs: list[Path] = []
    finding_counts: Counter[str] = Counter()
    layout_counts: Counter[str] = Counter()
    b_mats_pool: dict[str, dict[str, Any]] = {}
    spectral_done = 0
    inspected_candidates = 0

    for repo in repos:
        if len(adapter_records) >= limit:
            break
        inspected_candidates += 1
        repo_layout = classify_repo_layout(repo.siblings)
        layout_counts[repo_layout] += 1

        if only_root_safetensors and repo_layout != "root_safetensors":
            continue

        want_weights = spectral_done < spectral_limit
        try:
            local_dir = fetch_hf_adapter(
                repo.repo_id,
                cache_dir,
                include_weights=want_weights,
                max_weights_mb=max_weights_mb,
            )
        except Exception as exc:  # noqa: BLE001
            adapter_records.append(
                {
                    "repo_id": repo.repo_id,
                    "repo_layout": repo_layout,
                    "downloads": repo.downloads,
                    "likes": repo.likes,
                    "fetch_error": str(exc),
                }
            )
            continue

        meta_path = local_dir / ".cart_hf_meta.json"
        hf_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        weights_present_on_hub = hf_meta.get("weights_present_on_hub", [])
        weights_downloaded = bool(hf_meta.get("weights_downloaded", False))

        report = audit_adapters([local_dir])
        res = report.adapters[0]
        if weights_downloaded:
            audited_local_dirs.append(local_dir)

        filtered_findings = []
        for f in res.findings:
            if (
                f.code == "CART_PROV_NO_WEIGHTS"
                and not weights_downloaded
                and "adapter_model.safetensors" in weights_present_on_hub
            ):
                continue
            filtered_findings.append(f)

        if (
            not weights_downloaded
            and "adapter_model.safetensors" not in weights_present_on_hub
            and "adapter_model.bin" in weights_present_on_hub
        ):
            filtered_findings.append(
                Finding(
                    code="CART_PROV_PICKLE_BIN",
                    severity="error",
                    engine="security",
                    field="adapter_model.bin",
                    message="Hub repo has legacy pickle adapter_model.bin without safetensors.",
                )
            )

        for f in filtered_findings:
            finding_counts[f.code] += 1

        weights_file = local_dir / "adapter_model.safetensors"
        if weights_downloaded and weights_file.is_file() and res.spectral is not None:
            spectral_done += 1
            if (
                res.spectral.num_lora_layers > 0
                and res.spectral.dead_layers < res.spectral.num_lora_layers
            ):
                _, b_mats = audit_safetensors_spectral(weights_file, res.config)
                if b_mats:
                    b_mats_pool[repo.repo_id] = b_mats

        spec_summary = None
        if res.spectral is not None:
            spec_summary = {
                "num_lora_layers": res.spectral.num_lora_layers,
                "dead_layers": res.spectral.dead_layers,
                "non_finite_layers": res.spectral.non_finite_layers,
                "total_delta_frobenius": round(res.spectral.total_delta_frobenius, 4),
                "mean_effective_rank": (
                    round(res.spectral.mean_effective_rank, 3)
                    if res.spectral.mean_effective_rank is not None
                    else None
                ),
                "extra_tensor_count": res.spectral.extra_tensor_count,
                "extra_tensor_samples": res.spectral.extra_tensor_samples,
            }

        cfg = res.config or {}
        adapter_records.append(
            {
                "repo_id": repo.repo_id,
                "repo_layout": repo_layout,
                "downloads": repo.downloads,
                "likes": repo.likes,
                "base_model_declared": cfg.get("base_model_name_or_path"),
                "base_model_revision": cfg.get("revision") or cfg.get("base_model_revision"),
                "peft_type": cfg.get("peft_type"),
                "rank": cfg.get("r"),
                "lora_alpha": cfg.get("lora_alpha"),
                "has_rank_pattern": bool(cfg.get("rank_pattern")),
                "has_modules_to_save": bool(cfg.get("modules_to_save")),
                "use_dora": bool(cfg.get("use_dora")),
                "use_rslora": bool(cfg.get("use_rslora")),
                "weights_present_on_hub": weights_present_on_hub,
                "weights_size_bytes": hf_meta.get("weights_size_bytes", {}),
                "weights_downloaded": weights_downloaded,
                "tokenizer_sha256": res.tokenizer_sha256,
                "has_chat_template": res.chat_template_sha256 is not None,
                "chat_template_sha256": res.chat_template_sha256,
                "spectral": spec_summary,
                "finding_codes": [f.code for f in filtered_findings],
                "error_count": sum(1 for f in filtered_findings if f.severity == "error"),
                "warning_count": sum(1 for f in filtered_findings if f.severity == "warning"),
            }
        )
        print(
            f"  [{len(adapter_records)}/{limit}] {repo.repo_id} "
            f"(spectral={weights_downloaded}, errs={adapter_records[-1]['error_count']}, "
            f"warns={adapter_records[-1]['warning_count']})",
            flush=True,
        )

    crowding_pairs: list[dict[str, Any]] = []
    pool_names = list(b_mats_pool.keys())
    for i in range(len(pool_names)):
        for j in range(i + 1, len(pool_names)):
            na, nb = pool_names[i], pool_names[j]
            pair_res = compute_b_space_crowding(na, b_mats_pool[na], nb, b_mats_pool[nb])
            if pair_res.shared_layers > 0:
                crowding_pairs.append(
                    {
                        "adapter_a": pair_res.adapter_a,
                        "adapter_b": pair_res.adapter_b,
                        "shared_layers": pair_res.shared_layers,
                        "mean_crowding": round(pair_res.mean_crowding, 4),
                        "max_crowding": round(pair_res.max_crowding, 4),
                        "max_principal_cos": round(pair_res.max_principal_cos, 4),
                        "mean_excess_ratio": round(pair_res.mean_excess_ratio, 2),
                        "max_excess_ratio": round(pair_res.max_excess_ratio, 2),
                        "most_crowded_layer": pair_res.most_crowded_layer,
                        "high_overlap": any(
                            f.code == "CART_CROWD_HIGH_OVERLAP" for f in pair_res.findings
                        ),
                    }
                )

    crowding_pairs.sort(
        key=lambda p: (p["max_principal_cos"], p["mean_excess_ratio"]), reverse=True
    )

    # Check stack-level tokenizer and chat template diversity across audited adapters
    distinct_tokenizers = len(
        {r["tokenizer_sha256"] for r in adapter_records if r.get("tokenizer_sha256")}
    )
    distinct_chat_templates = len(
        {r["chat_template_sha256"] for r in adapter_records if r.get("chat_template_sha256")}
    )

    scan_data = {
        "target_base_model": base_model,
        "candidates_inspected": inspected_candidates,
        "audited_count": sum(1 for r in adapter_records if "fetch_error" not in r),
        "spectral_audited_count": spectral_done,
        "distinct_tokenizers": distinct_tokenizers,
        "distinct_chat_templates": distinct_chat_templates,
        "layout_counts": dict(layout_counts.most_common()),
        "finding_counts": dict(finding_counts.most_common()),
        "crowding_pair_count": len(crowding_pairs),
        "crowding_pairs": crowding_pairs,
        "adapters": adapter_records,
    }
    return scan_data, audited_local_dirs


def render_summary_markdown(scans: list[dict[str, Any]]) -> str:
    """Render a compact Markdown summary suitable for quick review without context bloat."""
    lines: list[str] = ["# Public Hugging Face LoRA Audit Summary", ""]
    for scan in scans:
        base = scan["target_base_model"]
        lines.append(f"## {base}")
        lines.append("")
        lines.append(
            f"- **Candidates inspected:** {scan['candidates_inspected']} | "
            f"**Audited:** {scan['audited_count']} | "
            f"**Spectral audited:** {scan['spectral_audited_count']} | "
            f"**Crowding pairs:** {scan['crowding_pair_count']}"
        )
        lines.append(
            f"- **Distinct hashes:** tokenizers={scan['distinct_tokenizers']}, "
            f"chat_templates={scan['distinct_chat_templates']}"
        )
        layouts = ", ".join(f"`{k}`: {v}" for k, v in scan["layout_counts"].items())
        lines.append(f"- **Hub repo layouts:** {layouts}")
        findings = ", ".join(f"`{k}`: {v}" for k, v in scan["finding_counts"].items())
        lines.append(f"- **Top findings:** {findings or 'none'}")
        lines.append("")

        lines.append("| Repo | DL | r (eff) | Layers (dead) | ||dW||_F | Extra | Findings |")
        lines.append("| :--- | ---: | :--- | :--- | ---: | ---: | :--- |")
        for a in scan["adapters"]:
            if "fetch_error" in a:
                lines.append(f"| `{a['repo_id']}` | {a['downloads']} | err | - | - | - | fetch_error |")
                continue
            sp = a.get("spectral")
            r_val = a.get("rank")
            if sp and sp.get("mean_effective_rank") is not None:
                r_str = f"{r_val} ({sp['mean_effective_rank']:.1f})"
            else:
                r_str = str(r_val)
            layers_str = f"{sp['num_lora_layers']} ({sp['dead_layers']})" if sp else "meta-only"
            frob_str = f"{sp['total_delta_frobenius']:.2f}" if sp else "-"
            extra_str = str(sp["extra_tensor_count"]) if sp else "-"
            codes = ", ".join(a["finding_codes"]) if a["finding_codes"] else "clean"
            lines.append(
                f"| `{a['repo_id']}` | {a['downloads']} | {r_str} | {layers_str} | "
                f"{frob_str} | {extra_str} | `{codes}` |"
            )
        lines.append("")

        pairs = scan.get("crowding_pairs", [])
        if pairs:
            flagged = sum(1 for p in pairs if p["high_overlap"])
            lines.append(f"### Top B-Space Crowding Pairs ({flagged}/{len(pairs)} flagged)")
            lines.append("")
            lines.append("| Pair | Shared | Mean | Max cos | Excess (max) | Peak Layer | Flag |")
            lines.append("| :--- | ---: | ---: | ---: | :--- | :--- | :--- |")
            for p in pairs[:6]:
                short_a = p["adapter_a"].split("/")[-1]
                short_b = p["adapter_b"].split("/")[-1]
                peak = (p["most_crowded_layer"] or "").replace("base_model.model.model.", "")
                flag = "WARN" if p["high_overlap"] else "ok"
                lines.append(
                    f"| `{short_a}` × `{short_b}` | {p['shared_layers']} | "
                    f"{p['mean_crowding']:.3f} | {p['max_principal_cos']:.3f} | "
                    f"{p['mean_excess_ratio']:.1f}x ({p['max_excess_ratio']:.1f}x) | "
                    f"`{peak}` | {flag} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan public Hugging Face PEFT LoRA repos.")
    parser.add_argument(
        "--base-models",
        nargs="+",
        default=["Qwen/Qwen3-4B"],
        help="Base models to scan.",
    )
    parser.add_argument("--limit", type=int, default=10, help="Repos per base model (default: 10).")
    parser.add_argument(
        "--spectral-limit",
        type=int,
        default=10,
        help="Max repos per base model for full safetensors spectral + B-space audit.",
    )
    parser.add_argument(
        "--only-root-safetensors",
        action="store_true",
        help="Only fetch repos with root adapter_model.safetensors (still logs skipped layouts).",
    )
    parser.add_argument(
        "--max-weights-mb",
        type=float,
        default=150.0,
        help="Skip downloading safetensors larger than this MB cap.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cart_cache/hf"),
        help="Local cache folder for downloaded files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("audit_out/qwen3-audit-10"),
        help="Output directory for summary.md, raw.json, and adapter.lock.json.",
    )
    parser.add_argument(
        "--cleanup-cache",
        action="store_true",
        help="Delete downloaded adapter cache directory immediately after writing outputs.",
    )
    args = parser.parse_args(argv)

    all_scans: list[dict[str, Any]] = []
    all_local_dirs: list[Path] = []
    for base in args.base_models:
        scan_data, local_dirs = scan_base_model(
            base,
            limit=args.limit,
            spectral_limit=args.spectral_limit,
            max_weights_mb=args.max_weights_mb,
            cache_dir=args.cache_dir,
            only_root_safetensors=args.only_root_safetensors,
        )
        all_scans.append(scan_data)
        all_local_dirs.extend(local_dirs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "raw.json"
    summary_path = args.out_dir / "summary.md"
    lock_path = args.out_dir / "adapter.lock.json"

    raw_path.write_text(json.dumps({"scans": all_scans}, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary_markdown(all_scans), encoding="utf-8")

    if all_local_dirs:
        combined = audit_adapters(all_local_dirs)
        combined.to_lockfile().write(lock_path)

    if args.cleanup_cache and args.cache_dir.exists():
        import shutil

        shutil.rmtree(args.cache_dir)
        print(f"Cleaned up cache      -> {args.cache_dir}")

    print(f"\nWrote compact summary -> {summary_path}")
    print(f"Wrote raw metrics     -> {raw_path}")
    if all_local_dirs:
        print(f"Wrote lockfile        -> {lock_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

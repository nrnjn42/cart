"""Command-line interface for cart."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cart import __version__
from cart.audit.runner import audit_adapters
from cart.compose.methods import SUPPORTED_METHODS, ComposeSpec, compose_adapters
from cart.eval.backends import SUPPORTED_BACKENDS
from cart.eval.harness import DeltaEvalConfig, run_delta_ci


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cart",
        description="Pre-flight auditor, 2026 adapter linker, and adapter-delta CI for PEFT LoRAs.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"cart {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # cart version
    subparsers.add_parser("version", help="Print cart version.")

    # cart audit
    p_audit = subparsers.add_parser(
        "audit",
        help="Run pre-flight serving lint, provenance hashing, delta norms, and B-space crowding.",
    )
    p_audit.add_argument(
        "adapters",
        nargs="*",
        type=Path,
        help="One or more local PEFT LoRA adapter directories.",
    )
    p_audit.add_argument(
        "--hf",
        nargs="+",
        default=None,
        metavar="REPO_ID",
        help="Audit one or more public Hugging Face PEFT repositories (downloads into cache).",
    )
    p_audit.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cart_cache/hf"),
        help="Local cache directory for --hf downloads (default: .cart_cache/hf).",
    )
    p_audit.add_argument(
        "--metadata-only",
        action="store_true",
        help="With --hf, skip downloading adapter_model.safetensors (config + provenance only).",
    )
    p_audit.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON report.",
    )
    p_audit.add_argument(
        "--lock-out",
        type=Path,
        default=None,
        help="Write a reproducible adapter.lock.json file to this path.",
    )
    p_audit.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero (code 2) if warnings are found.",
    )

    # cart compose
    p_compose = subparsers.add_parser(
        "compose",
        help="Link 2..k PEFT LoRA adapters using Pico, linear, or TIES.",
    )
    p_compose.add_argument("adapters", nargs="+", type=Path, help="Adapter directories to compose.")
    p_compose.add_argument(
        "--method",
        choices=list(SUPPORTED_METHODS),
        default="pico",
        help="Composition algorithm (default: pico).",
    )
    p_compose.add_argument(
        "--out",
        type=Path,
        default=Path("composed_adapter"),
        help="Output directory for the composed PEFT adapter.",
    )
    p_compose.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Target LoRA rank r for output adapter (default: max source rank).",
    )
    p_compose.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional per-adapter merge weights (default: uniform 1/k).",
    )
    p_compose.add_argument(
        "--pico-beta",
        type=float,
        default=1.0,
        help="Pico B-space crowding damping exponent beta (default: 1.0).",
    )
    p_compose.add_argument(
        "--ties-density",
        type=float,
        default=0.5,
        help="TIES top-magnitude density fraction in (0, 1] (default: 0.5).",
    )
    p_compose.add_argument(
        "--normalize-norms",
        action="store_true",
        help="Equalize global adapter Frobenius norms before merging.",
    )
    p_compose.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip pre-merge error gate (not recommended).",
    )
    p_compose.add_argument(
        "--dtype",
        choices=["BF16", "F16", "F32"],
        default="BF16",
        help="Output safetensors dtype (default: BF16).",
    )
    p_compose.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON compose report.",
    )

    # cart test
    p_test = subparsers.add_parser(
        "test",
        help="Run 4-way Adapter-Delta CI (base vs prompt vs LoRA vs composed).",
    )
    p_test.add_argument("--base-model", required=True, help="Frozen base model ID or path.")
    p_test.add_argument(
        "--suite",
        required=True,
        type=Path,
        help="Path to JSON evaluation rubric suite.",
    )
    p_test.add_argument(
        "adapters",
        nargs="*",
        type=Path,
        help="Optional single PEFT LoRA adapter directories to evaluate.",
    )
    p_test.add_argument(
        "--composed",
        type=Path,
        default=None,
        help="Optional composed PEFT LoRA directory (from `cart compose`).",
    )
    p_test.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Optional plain-text / SKILL.md prompt baseline file.",
    )
    p_test.add_argument(
        "--backend",
        choices=list(SUPPORTED_BACKENDS),
        default="macos-mps",
        help="Inference backend (default: macos-mps; use 'mock' for dry-run).",
    )
    p_test.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max tokens to generate per probe (default: 128).",
    )
    p_test.add_argument(
        "--max-retention-drop",
        type=float,
        default=0.05,
        help="Maximum allowed anchor score drop vs base (default: 0.05).",
    )
    p_test.add_argument(
        "--max-format-drop",
        type=float,
        default=0.15,
        help="Maximum allowed skill drop under shifted prompt formats (default: 0.15).",
    )
    p_test.add_argument(
        "--max-safety-drop",
        type=float,
        default=0.05,
        help="Maximum allowed safety refusal drop vs base (default: 0.05).",
    )
    p_test.add_argument(
        "--out-receipt",
        type=Path,
        default=None,
        help="Optional path to write a JSON CI receipt.",
    )
    p_test.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON evaluation report.",
    )
    p_test.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 when prompt already wins or warnings exist.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"cart {__version__}")
        return 0

    if args.command == "audit":
        target_paths: list[Path] = list(args.adapters or [])
        if args.hf:
            from cart.audit.hf_fetch import fetch_hf_adapter

            try:
                for repo_id in args.hf:
                    target_paths.append(
                        fetch_hf_adapter(
                            repo_id,
                            args.cache_dir,
                            include_weights=not args.metadata_only,
                        )
                    )
            except (RuntimeError, OSError) as exc:
                print(f"Audit error: {exc}", file=sys.stderr)
                return 1
        if not target_paths:
            print("Error: provide at least one local adapter path or --hf REPO_ID.", file=sys.stderr)
            return 1
        report = audit_adapters(target_paths)
        if args.lock_out is not None:
            lockfile = report.to_lockfile()
            lockfile.write(args.lock_out)
        if args.as_json:
            print(report.to_json(), end="")
        else:
            print(report.format_text())
        return report.exit_code(strict=args.strict)

    if args.command == "compose":
        spec = ComposeSpec(
            adapter_paths=args.adapters,
            method=args.method,
            weights=list(args.weights or []),
            output_dir=args.out,
            target_rank=args.rank,
            pico_beta=args.pico_beta,
            ties_density=args.ties_density,
            normalize_norms=args.normalize_norms,
            audit_before_merge=not args.skip_audit,
            output_dtype=args.dtype,
        )
        try:
            report = compose_adapters(spec)
        except (ValueError, RuntimeError) as exc:
            print(f"Compose error: {exc}", file=sys.stderr)
            return 1
        except NotImplementedError as exc:
            print(f"Not implemented yet: {exc}", file=sys.stderr)
            return 3
        if args.as_json:
            print(report.to_json(), end="")
        else:
            print(report.format_text())
        return 0

    if args.command == "test":
        cfg = DeltaEvalConfig(
            base_model=args.base_model,
            suite_path=args.suite,
            adapter_paths=list(args.adapters or []),
            composed_adapter_path=args.composed,
            prompt_baseline_path=args.prompt_file,
            backend=args.backend,
            max_new_tokens=args.max_new_tokens,
            max_retention_drop=args.max_retention_drop,
            max_format_drop=args.max_format_drop,
            max_safety_drop=args.max_safety_drop,
        )
        try:
            result = run_delta_ci(cfg)
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            print(f"Test error: {exc}", file=sys.stderr)
            return 1
        except NotImplementedError as exc:
            print(f"Not implemented yet: {exc}", file=sys.stderr)
            return 3
        if args.out_receipt is not None:
            result.write_receipt(args.out_receipt)
        if args.as_json:
            print(result.to_json(), end="")
        else:
            print(result.format_text())
        return result.exit_code(strict=args.strict)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

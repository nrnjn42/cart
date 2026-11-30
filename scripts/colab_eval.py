"""Self-contained Colab GPU runner for `cart` (audit -> compose -> test).

Usage from local terminal via official `google-colab-cli`:
    colab run --gpu L4 scripts/colab_eval.py

Or with custom suite, local/HF adapters, and composition methods:
    python scripts/colab_eval.py \\
        --suite examples/skill_separation_suite.json \\
        --adapters /tmp/cart_demo_loras/kql_pipe /tmp/cart_demo_loras/pii_vault /tmp/cart_demo_loras/ops_route \\
        --methods linear,pico,ties \\
        --output skill_separation_receipt.json

Downloads any Hugging Face LoRAs and writes composed adapters into ephemeral
disk (`/tmp/cart_colab`), runs `audit -> compose -> 4-way cart test`, writes a
compact JSON receipt, and cleans up ephemeral files.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Avoid 60s timeout probing Colab's UI-only Secrets vault during CLI runs
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B"
DEFAULT_ADAPTERS: tuple[str, ...] = (
    "KittyLM/kittylm-qwen3-4b",
    "Pablox0333/qwen3-4b-redactor-udec-d4",
)
VALID_METHODS: tuple[str, ...] = ("linear", "pico", "ties")


def _ensure_deps(*, need_hf_eval: bool = True) -> None:
    if not need_hf_eval:
        return
    try:
        import accelerate  # noqa: F401
        import peft  # noqa: F401
        import transformers  # noqa: F401

        import cart  # noqa: F401
    except ImportError:
        print("Installing runtime dependencies on Colab VM...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "numpy>=2.2",
                "huggingface-hub>=2.0",
                "transformers>=5.20.0",
                "peft>=0.21.0",
                "safetensors>=0.7.0",
                "accelerate>=1.10.0",
            ]
        )

    # Colab images sometimes ship an older preinstalled torchao (e.g., 0.10.0) that
    # breaks newer peft's dispatch check; uninstall unused torchao cleanly if incompatible.
    try:
        from peft.import_utils import is_torchao_available  # type: ignore[import-not-found]

        is_torchao_available()
    except ImportError as exc:
        if "torchao" in str(exc):
            print("Removing incompatible preinstalled torchao on Colab VM...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
            import importlib

            importlib.invalidate_caches()
            for mod_name in [m for m in sys.modules if m == "torchao" or m.startswith("torchao.")]:
                sys.modules.pop(mod_name, None)
            import peft.import_utils as piu  # type: ignore[import-not-found]

            if hasattr(piu.is_torchao_available, "cache_clear"):
                piu.is_torchao_available.cache_clear()


def _parse_adapter_specs(raw_items: list[str] | None) -> list[str]:
    if not raw_items:
        return list(DEFAULT_ADAPTERS)
    parsed: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    if len(parsed) < 2:
        raise ValueError("Provide at least 2 adapters via --adapters.")
    return parsed


def _parse_methods(raw: str) -> list[str]:
    methods: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if not cleaned:
            continue
        if cleaned not in VALID_METHODS:
            raise ValueError(f"Unsupported method {cleaned!r}; choose from {VALID_METHODS}.")
        if cleaned not in methods:
            methods.append(cleaned)
    if not methods:
        raise ValueError(f"Provide at least one method via --methods ({VALID_METHODS}).")
    return methods


def build_parser() -> argparse.ArgumentParser:
    default_suite = Path(__file__).resolve().parents[1] / "examples" / "sample_suite.json"
    parser = argparse.ArgumentParser(
        description="Run cart audit -> compose (linear/pico/ties) -> 4-way cart test."
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Frozen base model ID (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=default_suite,
        help=f"Path to evaluation JSON suite (default: {default_suite.name}).",
    )
    parser.add_argument(
        "--adapters",
        nargs="+",
        default=None,
        help=(
            "Two or more local PEFT adapter dirs or HF repo IDs (space- or comma-separated). "
            f"Default: {', '.join(DEFAULT_ADAPTERS)}."
        ),
    )
    parser.add_argument(
        "--methods",
        default="linear,pico,ties",
        help="Comma-separated composition methods from linear,pico,ties (default: linear,pico,ties).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("colab_receipt.json"),
        help="Output path for compact JSON receipt (default: colab_receipt.json).",
    )
    parser.add_argument(
        "--backend",
        default="cuda",
        choices=["cuda", "macos-mps", "macos-mlx", "cpu", "mock"],
        help="Inference backend for cart test (default: cuda).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max tokens generated per probe (default: 128).",
    )
    parser.add_argument(
        "--pico-beta",
        type=float,
        default=1.0,
        help="Pico B-space crowding damping exponent beta (default: 1.0).",
    )
    parser.add_argument(
        "--ties-density",
        type=float,
        default=0.5,
        help="TIES top-magnitude density fraction in (0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--no-normalize-norms",
        action="store_true",
        help="Disable global Frobenius norm equalization before merging.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/cart_colab"),
        help="Ephemeral working directory for HF downloads and composed adapters.",
    )
    parser.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Keep ephemeral working directory after completion.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    adapter_specs = _parse_adapter_specs(args.adapters)
    methods = _parse_methods(args.methods)

    # Support running from repo root or standalone cart checkout
    here = Path(__file__).resolve()
    src_dir = here.parents[1] / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    _ensure_deps(need_hf_eval=(args.backend != "mock"))

    from cart.audit.hf_fetch import fetch_hf_adapter
    from cart.audit.runner import audit_adapters
    from cart.compose.methods import ComposeSpec, compose_adapters
    from cart.eval.harness import DeltaEvalConfig, run_delta_ci

    suite_path = args.suite.resolve()
    if not suite_path.is_file():
        raise FileNotFoundError(
            f"Could not locate evaluation suite at {suite_path}. "
            "Pass --suite with a valid JSON suite path."
        )

    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    normalize_norms = not args.no_normalize_norms

    try:
        print(f"1/4 Resolving {len(adapter_specs)} adapter(s)...", flush=True)
        adapter_dirs: list[Path] = []
        for spec in adapter_specs:
            local_candidate = Path(spec)
            if local_candidate.is_dir():
                resolved = local_candidate.resolve()
                print(f"  [local] {resolved}", flush=True)
                adapter_dirs.append(resolved)
            else:
                print(f"  [hf] fetching {spec}...", flush=True)
                adapter_dirs.append(fetch_hf_adapter(spec, work_dir / "hf", include_weights=True))

        print("2/4 Running pre-flight cart audit...", flush=True)
        audit_rep = audit_adapters(adapter_dirs)
        print(audit_rep.format_text(), flush=True)

        print(f"3/4 Composing adapters ({', '.join(methods)})...", flush=True)
        composed_dirs: dict[str, Path] = {}
        compose_reports: dict[str, dict[str, Any]] = {}
        for method in methods:
            out_dir = work_dir / f"composed_{method}"
            rep = compose_adapters(
                ComposeSpec(
                    adapter_paths=adapter_dirs,
                    method=method,  # type: ignore[arg-type]
                    normalize_norms=normalize_norms,
                    pico_beta=args.pico_beta,
                    ties_density=args.ties_density,
                    output_dir=out_dir,
                )
            )
            composed_dirs[method] = out_dir
            compose_reports[method] = rep.to_dict()
            print(rep.format_text(), flush=True)
        gc.collect()

        # Evaluate base, prompt, every single adapter, and every composed method in one pass
        primary_method = "pico" if "pico" in composed_dirs else methods[-1]
        other_composed = [
            composed_dirs[m] for m in methods if m != primary_method
        ]
        print(
            f"4/4 Running 4-way cart test on {args.backend} "
            f"(methods={', '.join(methods)})...",
            flush=True,
        )
        eval_res = run_delta_ci(
            DeltaEvalConfig(
                base_model=args.base_model,
                suite_path=suite_path,
                adapter_paths=[*adapter_dirs, *other_composed],
                composed_adapter_path=composed_dirs[primary_method],
                backend=args.backend,
                max_new_tokens=args.max_new_tokens,
            )
        )
        print(eval_res.format_text(), flush=True)

        receipt: dict[str, Any] = {
            "config": {
                "base_model": args.base_model,
                "suite": str(suite_path),
                "adapters": adapter_specs,
                "methods": methods,
                "backend": args.backend,
                "normalize_norms": normalize_norms,
                "pico_beta": args.pico_beta,
                "ties_density": args.ties_density,
                "max_new_tokens": args.max_new_tokens,
            },
            "audit": audit_rep.to_dict(),
            "compose": compose_reports,
            "eval": eval_res.to_dict(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Saved compact receipt -> {args.output.resolve()}", flush=True)
    finally:
        if not args.keep_workdir and work_dir.exists():
            shutil.rmtree(work_dir)
            print(f"Cleaned up ephemeral {work_dir} weights.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

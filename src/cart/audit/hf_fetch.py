"""Hugging Face Hub discovery and adapter download helpers for cart audit."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cart import __version__

METADATA_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
)
WEIGHT_FILES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_model.bin",
)


@dataclass(frozen=True)
class HFRepoSummary:
    """Compact metadata for a public Hugging Face PEFT repository."""

    repo_id: str
    downloads: int
    likes: int
    last_modified: str | None
    tags: tuple[str, ...]
    siblings: tuple[str, ...]
    weights_filename: str | None
    weights_size_bytes: int | None


def _get_hf_api() -> Any:
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required for --hf operations. "
            "Install with: uv pip install -e '.[hf]'"
        ) from exc
    return HfApi()


def discover_peft_repos(
    base_model: str,
    *,
    limit: int = 60,
    search_terms: list[str] | None = None,
) -> list[HFRepoSummary]:
    """Discover public Hugging Face PEFT LoRA repos targeting a base model.

    Queries the structured `base_model:adapter:<base_model>` tag first, then
    falls back to search terms filtered by `peft` tag to fill up to `limit`.
    """
    api = _get_hf_api()
    seen: set[str] = set()
    collected: list[HFRepoSummary] = []

    def _consume(models_iter: Any) -> None:
        for info in models_iter:
            if len(collected) >= limit:
                break
            repo_id = getattr(info, "id", None)
            if not repo_id or repo_id in seen:
                continue
            if getattr(info, "private", False) or getattr(info, "gated", False):
                continue
            seen.add(repo_id)

            siblings_raw = getattr(info, "siblings", None) or []
            sibling_names: list[str] = []
            weights_file: str | None = None
            weights_size: int | None = None
            for sib in siblings_raw:
                fname = getattr(sib, "rfilename", None)
                if not fname:
                    continue
                sibling_names.append(fname)
                if fname == "adapter_model.safetensors" or (
                    fname == "adapter_model.bin" and weights_file is None
                ):
                    weights_file = fname
                    weights_size = getattr(sib, "size", None)

            tags = tuple(getattr(info, "tags", None) or ())
            collected.append(
                HFRepoSummary(
                    repo_id=repo_id,
                    downloads=int(getattr(info, "downloads", 0) or 0),
                    likes=int(getattr(info, "likes", 0) or 0),
                    last_modified=str(getattr(info, "last_modified", "") or "") or None,
                    tags=tags,
                    siblings=tuple(sibling_names),
                    weights_filename=weights_file,
                    weights_size_bytes=weights_size,
                )
            )

    # 1. Structured Hugging Face base_model adapter tag (most accurate)
    tag_queries = [
        [f"base_model:adapter:{base_model}"],
        [f"base_model:{base_model}", "peft"],
    ]
    last_error: Exception | None = None
    succeeded_any = False

    for tag_filter in tag_queries:
        if len(collected) >= limit:
            break
        try:
            models = api.list_models(
                filter=tag_filter,
                gated=False,
                sort="downloads",
                limit=limit * 2,
                full=True,
                fetch_config=False,
            )
            _consume(models)
            succeeded_any = True
        except TypeError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue

    # 2. Fallback keyword search with peft tag if structured tags yielded fewer than limit
    if len(collected) < limit:
        terms = search_terms or [base_model.split("/")[-1]]
        for term in terms:
            if len(collected) >= limit:
                break
            try:
                models = api.list_models(
                    search=term,
                    filter="peft",
                    gated=False,
                    sort="downloads",
                    limit=limit * 2,
                    full=True,
                    fetch_config=False,
                )
                _consume(models)
                succeeded_any = True
            except TypeError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

    if not succeeded_any and last_error is not None:
        raise last_error

    collected.sort(key=lambda r: (r.downloads, r.likes), reverse=True)
    return collected[:limit]


def fetch_hf_adapter(
    repo_id: str,
    cache_dir: str | Path,
    *,
    include_weights: bool = True,
    max_weights_mb: float | None = None,
) -> Path:
    """Download adapter metadata (and optionally weights) into a local folder."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required for --hf operations. "
            "Install with: uv pip install -e '.[hf]'"
        ) from exc

    api = _get_hf_api()
    local_dir = Path(cache_dir) / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)

    info = api.model_info(repo_id, files_metadata=True)
    sibling_sizes: dict[str, int | None] = {}
    for sib in getattr(info, "siblings", None) or []:
        fname = getattr(sib, "rfilename", None)
        if fname:
            sibling_sizes[fname] = getattr(sib, "size", None)

    files_to_get: list[str] = [f for f in METADATA_FILES if f in sibling_sizes]
    if include_weights:
        for wf in WEIGHT_FILES:
            if wf in sibling_sizes:
                size_bytes = sibling_sizes[wf]
                if (
                    max_weights_mb is not None
                    and size_bytes is not None
                    and size_bytes > max_weights_mb * 1024 * 1024
                ):
                    break
                files_to_get.append(wf)
                break  # prefer safetensors if both exist

    for fname in files_to_get:
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            local_dir=str(local_dir),
        )

    # Record HF repo metadata alongside downloaded files for downstream reports
    meta = {
        "repo_id": repo_id,
        "sha": getattr(info, "sha", None),
        "downloads": int(getattr(info, "downloads", 0) or 0),
        "likes": int(getattr(info, "likes", 0) or 0),
        "weights_present_on_hub": [wf for wf in WEIGHT_FILES if wf in sibling_sizes],
        "weights_size_bytes": {
            wf: sibling_sizes[wf] for wf in WEIGHT_FILES if wf in sibling_sizes
        },
        "weights_downloaded": any((local_dir / wf).is_file() for wf in WEIGHT_FILES),
    }
    (local_dir / ".cart_hf_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return local_dir


def fetch_hf_json_stdlib(repo_id: str, filename: str, timeout: float = 15.0) -> dict[str, Any] | None:
    """Lightweight stdlib JSON fetch for a single file on Hugging Face Hub."""
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    encoded_file = urllib.parse.quote(filename, safe="/")
    url = f"https://huggingface.co/{encoded_repo}/raw/main/{encoded_file}"
    req = urllib.request.Request(url, headers={"User-Agent": f"cart-lora/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        return None

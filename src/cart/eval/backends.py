"""Modular inference backends for `cart test` (macOS-first; Linux/CUDA pluggable)."""

from __future__ import annotations

import gc
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

from cart.eval.mlx_adapter import convert_peft_to_mlx_adapter, is_mlx_adapter_dir

BackendName = Literal["macos-mps", "macos-mlx", "cpu", "cuda", "mock", "vllm-cuda"]
SUPPORTED_BACKENDS: tuple[BackendName, ...] = (
    "macos-mps",
    "macos-mlx",
    "cpu",
    "cuda",
    "mock",
    "vllm-cuda",
)


class InferenceBackend(Protocol):
    """Minimal pluggable backend interface for running 4-way adapter diffs."""

    name: str

    def generate(
        self,
        prompts: list[str],
        *,
        base_model: str,
        adapter_path: Path | None = None,
        system_prompt: str | None = None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        """Run deterministic generation for a batch of prompts."""
        ...

    def close(self) -> None:
        """Release cached model memory."""
        ...


class MockBackend:
    """Deterministic offline backend for CI dry-runs and unit tests."""

    def __init__(
        self,
        response_fn: Callable[[str, Path | None, str | None], str] | None = None,
    ) -> None:
        self.name = "mock"
        self._response_fn = response_fn

    def generate(
        self,
        prompts: list[str],
        *,
        base_model: str,
        adapter_path: Path | None = None,
        system_prompt: str | None = None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        if self._response_fn is not None:
            return [self._response_fn(p, adapter_path, system_prompt) for p in prompts]
        tag = adapter_path.name if adapter_path is not None else ("prompt" if system_prompt else "base")
        return [f"[{tag}] {p}" for p in prompts]

    def close(self) -> None:
        return None


class MacOSTorchPeftBackend:
    """Torch + PEFT backend for macOS Apple Silicon MPS, CPU, or Colab CUDA.

    Loads the frozen base model once, then attaches/unloads PEFT LoRAs per arm
    to keep VRAM / unified memory flat.
    """

    def __init__(self, *, device: Literal["mps", "cuda", "cpu"] = "mps") -> None:
        self._requested_name = "macos-mps" if device == "mps" else device
        self.name = self._requested_name
        self._device = device
        self._loaded_base_id: str | None = None
        self._base_model: Any = None
        self._tokenizer: Any = None

    def _ensure_base_loaded(self, base_model: str) -> None:
        if self._loaded_base_id == base_model and self._base_model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Backend {self.name!r} requires torch, transformers, and peft. "
                "Install with: uv pip install -e '.[eval]'"
            ) from exc

        self.close()
        target_device = self._device
        if (target_device == "mps" and not torch.backends.mps.is_available()) or (
            target_device == "cuda" and not torch.cuda.is_available()
        ):
            print(
                f"Warning: requested backend {self._requested_name!r} is unavailable; "
                "falling back to 'cpu'.",
                file=sys.stderr,
            )
            target_device = "cpu"
            self.name = f"{self._requested_name}->cpu"
        else:
            self.name = self._requested_name
        if target_device == "cuda":
            # Ampere+ (SM >= 8.0, e.g. L4/A100) supports native BF16 tensor cores;
            # older Turing GPUs (SM 7.5, e.g. T4) lack native BF16 and require FP16.
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        elif target_device == "mps":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        try:
            loaded_model = AutoModelForCausalLM.from_pretrained(
                base_model,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            loaded_model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
        self._base_model = loaded_model.to(target_device)
        self._base_model.eval()
        self._loaded_base_id = base_model
        self._active_device = target_device

    def _format_prompt(self, prompt: str, system_prompt: str | None) -> str:
        tok = self._tokenizer
        if getattr(tok, "chat_template", None):
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            # Disable Qwen3 <think> reasoning preambles so rubric scorers grade direct
            # answers within max_new_tokens; fall back for tokenizers without this kwarg.
            try:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt

    def generate(
        self,
        prompts: list[str],
        *,
        base_model: str,
        adapter_path: Path | None = None,
        system_prompt: str | None = None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        import torch  # type: ignore[import-not-found]

        self._ensure_base_loaded(base_model)
        model = self._base_model
        peft_wrapped = False

        if adapter_path is not None:
            try:
                from peft import PeftModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "peft is required to mount LoRA adapters. Install with: "
                    "uv pip install -e '.[eval]'"
                ) from exc
            model = PeftModel.from_pretrained(self._base_model, str(adapter_path))
            model.eval()
            peft_wrapped = True

        outputs: list[str] = []
        # Decoder-only batched generation requires left-padding so new tokens align;
        # batch 8 on CUDA for GPU utilization, but keep 1 on MPS/CPU for steady memory.
        batch_size = 8 if self._active_device == "cuda" else 1
        orig_padding_side = getattr(self._tokenizer, "padding_side", "right")
        try:
            self._tokenizer.padding_side = "left"
            with torch.inference_mode():
                for start in range(0, len(prompts), batch_size):
                    chunk = prompts[start : start + batch_size]
                    rendered = [self._format_prompt(p, system_prompt) for p in chunk]
                    enc = self._tokenizer(
                        rendered,
                        return_tensors="pt",
                        padding=True,
                    ).to(self._active_device)
                    in_len = int(enc["input_ids"].shape[1])
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self._tokenizer.pad_token_id,
                    )
                    for row in gen:
                        new_tokens = row[in_len:]
                        outputs.append(
                            str(self._tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
                        )
        finally:
            self._tokenizer.padding_side = orig_padding_side
            if peft_wrapped:
                # unload() strips PEFT adapter wrappers without merging deltas into the base
                # model, preserving frozen base weights across subsequent eval arms.
                self._base_model = model.unload()
                del model
                gc.collect()
                if self._active_device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                elif self._active_device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return outputs

    def close(self) -> None:
        self._base_model = None
        self._tokenizer = None
        self._loaded_base_id = None
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass


class MacOSMlxBackend:
    """Native Apple Silicon MLX backend (`mlx-lm`) for fast local macOS evaluation.

    Loads the frozen base model once, mounts either native MLX adapters or
    standard Hugging Face PEFT LoRAs (converted on-the-fly with NumPy), and
    strips LoRA wrappers cleanly between eval arms.
    """

    def __init__(self) -> None:
        self.name = "macos-mlx"
        self._loaded_base_id: str | None = None
        self._base_model: Any = None
        self._tokenizer: Any = None

    def _ensure_base_loaded(self, base_model: str) -> None:
        if self._loaded_base_id == base_model and self._base_model is not None:
            return
        try:
            from mlx_lm import load as mlx_load  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Backend 'macos-mlx' requires mlx-lm. Install with: uv pip install -e '.[mlx]'"
            ) from exc

        self.close()
        model, tokenizer = mlx_load(base_model)
        model.eval()
        self._base_model = model
        self._tokenizer = tokenizer
        self._loaded_base_id = base_model

    def _format_prompt(self, prompt: str, system_prompt: str | None) -> str:
        tok = self._tokenizer
        has_tpl = bool(
            getattr(tok, "has_chat_template", None) or getattr(tok, "chat_template", None)
        )
        if has_tpl:
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            try:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt

    def _num_model_layers(self) -> int | None:
        layers = getattr(self._base_model, "layers", None)
        if layers is None and hasattr(self._base_model, "model"):
            layers = getattr(self._base_model.model, "layers", None)
        try:
            return len(layers) if layers is not None else None
        except TypeError:
            return None

    def generate(
        self,
        prompts: list[str],
        *,
        base_model: str,
        adapter_path: Path | None = None,
        system_prompt: str | None = None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            from mlx_lm import generate as mlx_generate  # type: ignore[import-not-found]
            from mlx_lm.tuner.utils import (  # type: ignore[import-not-found]
                load_adapters,
                remove_lora_layers,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Backend 'macos-mlx' requires mlx-lm. Install with: uv pip install -e '.[mlx]'"
            ) from exc

        self._ensure_base_loaded(base_model)

        sampler = None
        try:
            from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

            sampler = make_sampler(temp=0.0)
        except ImportError:
            sampler = None

        adapter_mounted = False
        outputs: list[str] = []
        try:
            if adapter_path is not None:
                resolved_adapter = Path(adapter_path)
                adapter_mounted = True
                if is_mlx_adapter_dir(resolved_adapter):
                    load_adapters(self._base_model, str(resolved_adapter))
                    mx.eval(self._base_model.parameters())
                    self._base_model.eval()
                else:
                    with tempfile.TemporaryDirectory(prefix="cart_mlx_adapter_") as tmp_dir:
                        mlx_dir = convert_peft_to_mlx_adapter(
                            resolved_adapter,
                            Path(tmp_dir),
                            num_model_layers=self._num_model_layers(),
                        )
                        load_adapters(self._base_model, str(mlx_dir))
                        mx.eval(self._base_model.parameters())
                        self._base_model.eval()

            for prompt in prompts:
                rendered = self._format_prompt(prompt, system_prompt)
                if sampler is not None:
                    try:
                        out = mlx_generate(
                            self._base_model,
                            self._tokenizer,
                            prompt=rendered,
                            max_tokens=max_new_tokens,
                            sampler=sampler,
                            verbose=False,
                        )
                    except TypeError:
                        out = mlx_generate(
                            self._base_model,
                            self._tokenizer,
                            prompt=rendered,
                            max_tokens=max_new_tokens,
                            temp=0.0,
                            verbose=False,
                        )
                else:
                    out = mlx_generate(
                        self._base_model,
                        self._tokenizer,
                        prompt=rendered,
                        max_tokens=max_new_tokens,
                        temp=0.0,
                        verbose=False,
                    )
                outputs.append(str(out).strip())
        finally:
            if adapter_mounted:
                remove_lora_layers(self._base_model)
                gc.collect()
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
        return outputs

    def close(self) -> None:
        self._base_model = None
        self._tokenizer = None
        self._loaded_base_id = None
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except ImportError:
            pass


class VllmCudaBackend:
    """Placeholder slot for Linux + CUDA vLLM multi-LoRA serving parity."""

    def __init__(self) -> None:
        self.name = "vllm-cuda"

    def generate(
        self,
        prompts: list[str],
        *,
        base_model: str,
        adapter_path: Path | None = None,
        system_prompt: str | None = None,
        max_new_tokens: int = 128,
    ) -> list[str]:
        raise NotImplementedError(
            "Backend 'vllm-cuda' targets Linux + NVIDIA CUDA and will be added later. "
            "On macOS, use --backend macos-mps, macos-mlx, cpu, or mock."
        )

    def close(self) -> None:
        return None


def create_backend(name: BackendName) -> InferenceBackend:
    """Instantiate a modular inference backend by name."""
    if name == "macos-mps":
        return MacOSTorchPeftBackend(device="mps")
    if name == "cuda":
        return MacOSTorchPeftBackend(device="cuda")
    if name == "cpu":
        return MacOSTorchPeftBackend(device="cpu")
    if name == "macos-mlx":
        return MacOSMlxBackend()
    if name == "mock":
        return MockBackend()
    if name == "vllm-cuda":
        return VllmCudaBackend()
    raise ValueError(f"Unsupported backend {name!r}; choose from {SUPPORTED_BACKENDS}.")

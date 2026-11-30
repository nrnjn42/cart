"""Modular 4-way Adapter-Delta CI harness (macOS-first backends; Linux/CUDA pluggable)."""

from cart.eval.backends import (
    SUPPORTED_BACKENDS,
    BackendName,
    InferenceBackend,
    MacOSMlxBackend,
    MacOSTorchPeftBackend,
    MockBackend,
    VllmCudaBackend,
    create_backend,
)
from cart.eval.harness import ArmMetrics, DeltaEvalConfig, DeltaEvalResult, run_delta_ci
from cart.eval.rubric import EvalSuite, FormatVariant, ProbeItem, load_suite, score_output

__all__ = [
    "SUPPORTED_BACKENDS",
    "ArmMetrics",
    "BackendName",
    "DeltaEvalConfig",
    "DeltaEvalResult",
    "EvalSuite",
    "FormatVariant",
    "InferenceBackend",
    "MacOSMlxBackend",
    "MacOSTorchPeftBackend",
    "MockBackend",
    "ProbeItem",
    "VllmCudaBackend",
    "create_backend",
    "load_suite",
    "run_delta_ci",
    "score_output",
]

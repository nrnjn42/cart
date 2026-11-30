"""Unit and CLI integration tests for cart audit."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cart.audit.runner import audit_adapters
from cart.cli import main
from cart.safetensors_io import HAS_NUMPY
from tests.fixtures import make_synthetic_lora


class TestCartAudit(unittest.TestCase):
    def test_healthy_adapter_passes_and_computes_exact_frobenius_norm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lora_dir = make_synthetic_lora(Path(tmp) / "healthy_lora", dtype="BF16")
            report = audit_adapters([lora_dir])

            self.assertEqual(report.total_errors, 0)
            self.assertEqual(report.total_warnings, 0)
            self.assertEqual(report.exit_code(strict=True), 0)

            res = report.adapters[0]
            self.assertEqual(res.status, "PASS")
            self.assertIsNotNone(res.spectral)
            assert res.spectral is not None
            # scale = 4/2 = 2.0, ||BA||_F = sqrt(2) -> 2*sqrt(2)
            self.assertAlmostEqual(res.spectral.total_delta_frobenius, 2.0 * math.sqrt(2.0), places=2)
            self.assertEqual(res.spectral.dead_layers, 0)

    def test_dead_adapter_fails_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dead_tensors = {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ],
            }
            lora_dir = make_synthetic_lora(Path(tmp) / "dead_lora", tensors=dead_tensors)
            report = audit_adapters([lora_dir])

            codes = {f.code for f in report.adapters[0].findings}
            self.assertIn("CART_SPEC_ALL_DEAD", codes)
            self.assertEqual(report.exit_code(), 1)

    def test_vllm_serving_pitfalls_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lora_dir = make_synthetic_lora(
                Path(tmp) / "risky_vllm_lora",
                revision=None,
                rank=128,
                lora_alpha=256.0,
                extra_config={
                    "rank_pattern": {"q_proj": 64},
                    "modules_to_save": ["lm_head"],
                    "use_dora": True,
                },
            )
            report = audit_adapters([lora_dir])
            codes = {f.code for f in report.adapters[0].findings}

            self.assertIn("CART_CFG_BASE_REV", codes)
            self.assertIn("CART_VLLM_HIGH_RANK", codes)
            self.assertIn("CART_VLLM_RANK_PATTERN", codes)
            self.assertIn("CART_VLLM_MODULES_TO_SAVE", codes)
            self.assertIn("CART_VLLM_DORA", codes)
            self.assertEqual(report.exit_code(strict=False), 0)
            self.assertEqual(report.exit_code(strict=True), 2)

    def test_pairwise_b_space_crowding_orthogonal_vs_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_a = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            b_first = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
            b_ortho = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            b_same = [[0.0, 2.0], [3.0, 0.0], [0.0, 0.0], [0.0, 0.0]]  # same span, swapped/scaled

            lora_1 = make_synthetic_lora(
                Path(tmp) / "lora_1",
                tensors={
                    "m.0.q_proj.lora_A.weight": base_a,
                    "m.0.q_proj.lora_B.weight": b_first,
                },
            )
            lora_ortho = make_synthetic_lora(
                Path(tmp) / "lora_ortho",
                tensors={
                    "m.0.q_proj.lora_A.weight": base_a,
                    "m.0.q_proj.lora_B.weight": b_ortho,
                },
            )
            lora_crowded = make_synthetic_lora(
                Path(tmp) / "lora_crowded",
                tensors={
                    "m.0.q_proj.lora_A.weight": base_a,
                    "m.0.q_proj.lora_B.weight": b_same,
                },
            )

            ortho_report = audit_adapters([lora_1, lora_ortho])
            self.assertEqual(len(ortho_report.crowding), 1)
            self.assertAlmostEqual(ortho_report.crowding[0].mean_crowding, 0.0, places=5)
            self.assertAlmostEqual(ortho_report.crowding[0].max_principal_cos, 0.0, places=5)
            self.assertAlmostEqual(ortho_report.crowding[0].mean_excess_ratio, 0.0, places=5)
            self.assertEqual(ortho_report.total_warnings, 0)

            crowded_report = audit_adapters([lora_1, lora_crowded])
            self.assertEqual(len(crowded_report.crowding), 1)
            self.assertAlmostEqual(crowded_report.crowding[0].mean_crowding, 1.0, places=5)
            self.assertAlmostEqual(crowded_report.crowding[0].max_principal_cos, 1.0, places=5)
            # d_out=4, r_max=2 -> expected_random=0.5 -> excess=1.0/0.5=2.0x
            self.assertAlmostEqual(crowded_report.crowding[0].mean_excess_ratio, 2.0, places=5)
            crowd_codes = {f.code for f in crowded_report.crowding[0].findings}
            self.assertIn("CART_CROWD_HIGH_OVERLAP", crowd_codes)

    def test_stack_base_mismatch_and_cli_lockfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lora_qwen = make_synthetic_lora(tmp_path / "lora_qwen", base_model="Qwen/Qwen3-4B")
            lora_llama = make_synthetic_lora(
                tmp_path / "lora_llama",
                base_model="meta-llama/Llama-3.2-3B-Instruct",
                chat_template="different-template",
            )
            lock_out = tmp_path / "adapter.lock.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", str(lora_qwen), str(lora_llama), "--json", "--lock-out", str(lock_out)])

            self.assertEqual(rc, 1)  # base mismatch is an error
            payload = json.loads(buf.getvalue())
            stack_codes = {f["code"] for f in payload["stack_findings"]}
            self.assertIn("CART_STACK_BASE_MISMATCH", stack_codes)
            self.assertIn("CART_STACK_TOKENIZER_DRIFT", stack_codes)
            self.assertIn("CART_STACK_CHAT_TEMPLATE_DRIFT", stack_codes)

            self.assertTrue(lock_out.is_file())
            lock_data = json.loads(lock_out.read_text(encoding="utf-8"))
            self.assertEqual(lock_data["lock_version"], "0.1")
            self.assertEqual(len(lock_data["adapters"]), 2)
            self.assertTrue(lock_data["adapters"][0]["lock_digest"].startswith("sha256:"))

    def test_local_base_path_and_quantized_base_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_base = make_synthetic_lora(
                tmp_path / "local_base_lora",
                base_model="/workspace/models/Qwen3-4B",
            )
            quant_base = make_synthetic_lora(
                tmp_path / "quant_base_lora",
                base_model="unsloth/Qwen3-4B-bnb-4bit",
            )
            report = audit_adapters([local_base, quant_base])
            codes_local = {f.code for f in report.adapters[0].findings}
            codes_quant = {f.code for f in report.adapters[1].findings}
            self.assertIn("CART_CFG_LOCAL_BASE_PATH", codes_local)
            self.assertIn("CART_CFG_QUANTIZED_BASE", codes_quant)

    def test_non_lora_extra_tensors_flagged_and_eff_rank_formatted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            extra_key = "base_model.model.embed_tokens.token_adapter.trainable_tokens_delta"
            tensors = {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ],
                extra_key: [
                    [0.1, 0.2, 0.3, 0.4],
                ],
            }
            lora_dir = make_synthetic_lora(Path(tmp) / "extra_tensor_lora", tensors=tensors)
            report = audit_adapters([lora_dir])

            res = report.adapters[0]
            self.assertIsNotNone(res.spectral)
            assert res.spectral is not None
            self.assertEqual(res.spectral.extra_tensor_count, 1)
            self.assertEqual(res.spectral.extra_tensor_samples, [extra_key])
            spec_dict = res.spectral.to_dict()
            self.assertEqual(spec_dict["extra_tensor_count"], 1)
            self.assertEqual(spec_dict["extra_tensor_samples"], [extra_key])

            non_lora_findings = [f for f in res.findings if f.code == "CART_SPEC_NON_LORA_TENSORS"]
            self.assertEqual(len(non_lora_findings), 1)
            self.assertEqual(non_lora_findings[0].severity, "warning")
            self.assertEqual(non_lora_findings[0].engine, "vllm/sglang")
            self.assertIn(extra_key, non_lora_findings[0].message)
            self.assertEqual(report.exit_code(strict=False), 0)
            self.assertEqual(report.exit_code(strict=True), 2)

            text = report.format_text()
            if HAS_NUMPY:
                self.assertIn("r=2 (eff=2.0)", text)
            else:
                self.assertIn("r=2 |", text)

    def test_classify_repo_layout(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "scan_hf_hub.py"
        spec = importlib.util.spec_from_file_location("scan_hf_hub", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        classify = module.classify_repo_layout

        self.assertEqual(classify(("adapter_config.json", "adapter_model.safetensors")), "root_safetensors")
        self.assertEqual(classify(("adapter_config.json", "adapter_model.bin")), "pickle_only")
        self.assertEqual(
            classify(("README.md", "task_a/adapter_model.safetensors")),
            "nested_multilora",
        )
        self.assertEqual(
            classify(("README.md", "task_a/adapter_config.json")),
            "nested_multilora",
        )
        self.assertEqual(classify(("README.md", "model-q4.gguf")), "gguf_mistagged")
        self.assertEqual(classify(("README.md", "adapter_config.json")), "missing_weights")

    def test_duplicate_basenames_disambiguated_in_audit_and_crowding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_a = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            b1 = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
            b2 = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            d1 = make_synthetic_lora(
                tmp_path / "run1" / "checkpoint-100",
                tensors={"m.0.q_proj.lora_A.weight": base_a, "m.0.q_proj.lora_B.weight": b1},
            )
            d2 = make_synthetic_lora(
                tmp_path / "run2" / "checkpoint-100",
                tensors={"m.0.q_proj.lora_A.weight": base_a, "m.0.q_proj.lora_B.weight": b2},
            )
            report = audit_adapters([d1, d2])
            self.assertEqual([a.name for a in report.adapters], ["checkpoint-100", "checkpoint-100#2"])
            self.assertEqual(len(report.crowding), 1)
            self.assertEqual(report.crowding[0].adapter_a, "checkpoint-100")
            self.assertEqual(report.crowding[0].adapter_b, "checkpoint-100#2")
            self.assertAlmostEqual(report.crowding[0].mean_crowding, 0.0, places=5)

    def test_bool_and_non_finite_config_and_all_nan_spectral(self) -> None:
        from cart.audit.config_rules import audit_adapter_config

        bad_cfg = {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen3-4B",
            "revision": "abc123",
            "r": True,
            "lora_alpha": float("nan"),
            "target_modules": ["q_proj"],
        }
        codes = {f.code for f in audit_adapter_config(bad_cfg)}
        self.assertIn("CART_CFG_RANK", codes)
        self.assertIn("CART_CFG_ALPHA", codes)

        bad_alpha_bool = {**bad_cfg, "r": 8, "lora_alpha": True}
        self.assertIn("CART_CFG_ALPHA", {f.code for f in audit_adapter_config(bad_alpha_bool)})

        with tempfile.TemporaryDirectory() as tmp:
            nan_tensors = {
                "m.0.q_proj.lora_A.weight": [[float("nan"), 0.0], [0.0, 1.0]],
                "m.0.q_proj.lora_B.weight": [[1.0, 0.0], [0.0, 1.0]],
            }
            lora_dir = make_synthetic_lora(Path(tmp) / "nan_lora", tensors=nan_tensors, dtype="F32")
            report = audit_adapters([lora_dir])
            spec_codes = {f.code for f in report.adapters[0].findings}
            self.assertIn("CART_SPEC_NON_FINITE", spec_codes)
            self.assertNotIn("CART_SPEC_NEAR_ZERO_ADAPTER", spec_codes)


if __name__ == "__main__":
    unittest.main()

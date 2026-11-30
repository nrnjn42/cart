"""Unit and CLI tests for `cart compose` (Pico, linear, TIES)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from cart.audit.runner import audit_adapters
from cart.cli import main
from cart.compose.methods import ComposeSpec, _pico_calibrate_b_matrices, compose_adapters
from cart.safetensors_io import read_tensors
from tests.fixtures import make_synthetic_lora


class TestCartCompose(unittest.TestCase):
    def test_pico_downscales_shared_direction_and_preserves_unique_directions(self) -> None:
        # Shared direction e0; unique directions e1 (adapter 1) and e2 (adapter 2)
        b1 = np.array(
            [
                [1.0, 0.0],  # shared e0
                [0.0, 1.0],  # unique e1
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array(
            [
                [1.0, 0.0],  # shared e0 (crowded!)
                [0.0, 0.0],
                [0.0, 1.0],  # unique e2
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        cal, num_damped = _pico_calibrate_b_matrices([b1, b2], beta=2.0)
        self.assertEqual(num_damped, 1)  # only the shared e0 direction has sigma = sqrt(2) > 1

        # Shared direction e0 should shrink relative to unique directions e1 / e2
        ratio_before = abs(b1[0, 0]) / abs(b1[1, 1])
        ratio_after = abs(cal[0][0, 0]) / abs(cal[0][1, 1])
        self.assertLess(ratio_after, ratio_before * 0.6)

        # Norms are preserved
        self.assertAlmostEqual(float(np.linalg.norm(cal[0])), float(np.linalg.norm(b1)), places=6)
        self.assertAlmostEqual(float(np.linalg.norm(cal[1])), float(np.linalg.norm(b2)), places=6)

    def test_compose_linear_exact_reconstruction_and_mismatched_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Adapter 1: rank 1, scale 1.0
            a1 = [[1.0, 0.0, 0.0, 0.0]]
            b1 = [[2.0], [0.0], [0.0], [0.0]]
            # Adapter 2: rank 2, scale 1.0, orthogonal to adapter 1
            a2 = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
            b2 = [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [0.0, 0.0]]

            d1 = make_synthetic_lora(
                tmp_path / "lora_r1",
                rank=1,
                lora_alpha=1.0,
                tensors={"m.0.q_proj.lora_A.weight": a1, "m.0.q_proj.lora_B.weight": b1},
            )
            d2 = make_synthetic_lora(
                tmp_path / "lora_r2",
                rank=2,
                lora_alpha=2.0,
                tensors={"m.0.q_proj.lora_A.weight": a2, "m.0.q_proj.lora_B.weight": b2},
            )
            out_dir = tmp_path / "merged_linear"
            report = compose_adapters(
                ComposeSpec(
                    adapter_paths=[d1, d2],
                    method="linear",
                    weights=[0.5, 0.5],
                    target_rank=3,
                    output_dir=out_dir,
                    output_dtype="F32",
                )
            )
            self.assertEqual(report.merged_layers, 1)
            self.assertAlmostEqual(report.mean_energy_retained, 1.0, places=5)

            _, loaded = read_tensors(out_dir / "adapter_model.safetensors")
            reconstructed = loaded["m.0.q_proj.lora_B.weight"] @ loaded["m.0.q_proj.lora_A.weight"]
            expected = 0.5 * (np.array(b1) @ np.array(a1)) + 0.5 * (np.array(b2) @ np.array(a2))
            np.testing.assert_allclose(reconstructed, expected, atol=1e-5)

            # Output adapter itself passes cart audit cleanly
            post = audit_adapters([out_dir])
            self.assertEqual(post.total_errors, 0)

    def test_compose_pico_and_ties_cli_with_norm_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Adapter 1 has 10x larger norm than Adapter 2; both share output dim 0
            a1 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            b1 = [[10.0, 0.0], [0.0, 10.0], [0.0, 0.0], [0.0, 0.0]]
            a2 = [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
            b2 = [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]

            d1 = make_synthetic_lora(
                tmp_path / "big_lora",
                rank=2,
                lora_alpha=2.0,
                tensors={"m.0.q_proj.lora_A.weight": a1, "m.0.q_proj.lora_B.weight": b1},
            )
            d2 = make_synthetic_lora(
                tmp_path / "small_lora",
                rank=2,
                lora_alpha=2.0,
                tensors={"m.0.q_proj.lora_A.weight": a2, "m.0.q_proj.lora_B.weight": b2},
            )

            for method in ("pico", "ties"):
                out_dir = tmp_path / f"out_{method}"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main(
                        [
                            "compose",
                            str(d1),
                            str(d2),
                            "--method",
                            method,
                            "--normalize-norms",
                            "--rank",
                            "4",
                            "--out",
                            str(out_dir),
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["method"], method)
                self.assertTrue((out_dir / "adapter_model.safetensors").is_file())
                self.assertTrue((out_dir / "adapter_config.json").is_file())
                self.assertTrue((out_dir / "adapter.lock.json").is_file())
                # With --normalize-norms, both adapters have balanced alignment > 0.5
                self.assertGreater(payload["mean_source_cosines"]["big_lora"], 0.5)
                self.assertGreater(payload["mean_source_cosines"]["small_lora"], 0.5)

    def test_compose_blocks_mismatched_base_models_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            d1 = make_synthetic_lora(tmp_path / "qwen", base_model="Qwen/Qwen3-4B")
            d2 = make_synthetic_lora(tmp_path / "llama", base_model="meta-llama/Llama-3.2-3B-Instruct")
            with self.assertRaises(ValueError):
                compose_adapters(ComposeSpec(adapter_paths=[d1, d2], output_dir=tmp_path / "out"))

    def test_compose_validates_rank_ties_density_and_omits_custom_config_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            d1 = make_synthetic_lora(tmp_path / "run1" / "checkpoint-100")
            d2 = make_synthetic_lora(tmp_path / "run2" / "checkpoint-100")

            for bad_rank in (0, -4):
                with self.assertRaises(ValueError):
                    compose_adapters(
                        ComposeSpec(
                            adapter_paths=[d1, d2],
                            target_rank=bad_rank,
                            output_dir=tmp_path / "bad_r",
                        )
                    )

            for bad_density in (0.0, -0.5, 1.2, float("nan")):
                with self.assertRaises(ValueError):
                    compose_adapters(
                        ComposeSpec(
                            adapter_paths=[d1, d2],
                            method="ties",
                            ties_density=bad_density,
                            output_dir=tmp_path / "bad_d",
                        )
                    )

            out_dir = tmp_path / "merged_dups"
            report = compose_adapters(
                ComposeSpec(adapter_paths=[d1, d2], method="pico", output_dir=out_dir)
            )
            self.assertEqual(report.source_adapters, ["checkpoint-100", "checkpoint-100#2"])
            self.assertEqual(
                set(report.mean_source_cosines.keys()), {"checkpoint-100", "checkpoint-100#2"}
            )

            cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("cart_compose", cfg)
            header, _ = read_tensors(out_dir / "adapter_model.safetensors")
            self.assertEqual(header.metadata.get("cart_compose_method"), "pico")
            self.assertEqual(
                header.metadata.get("cart_source_adapters"), "checkpoint-100,checkpoint-100#2"
            )

    def test_compose_pre_merge_error_includes_crowding_dim_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            d1 = make_synthetic_lora(
                tmp_path / "a1",
                tensors={
                    "m.0.q_proj.lora_A.weight": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                    "m.0.q_proj.lora_B.weight": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
                },
            )
            d2 = make_synthetic_lora(
                tmp_path / "a2",
                tensors={
                    "m.0.q_proj.lora_A.weight": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                    "m.0.q_proj.lora_B.weight": [[1.0, 0.0], [0.0, 1.0]],
                },
            )
            with self.assertRaises(ValueError) as ctx:
                compose_adapters(ComposeSpec(adapter_paths=[d1, d2], output_dir=tmp_path / "out"))
            self.assertIn("CART_CROWD_DIM_MISMATCH", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

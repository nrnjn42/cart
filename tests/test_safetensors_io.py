"""Round-trip tests for spec-compliant F32, F16, and BF16 .safetensors I/O."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from cart.safetensors_io import (
    HAS_NUMPY,
    MAX_HEADER_SIZE,
    _encode_flat_floats,
    np,
    read_header,
    read_tensors,
    write_safetensors,
)


class TestSafetensorsIO(unittest.TestCase):
    def test_roundtrip_f32_f16_bf16(self) -> None:
        sample = {
            "layer.lora_A.weight": [[1.5, -2.25, 0.0], [0.5, 4.0, -1.0]],
            "layer.lora_B.weight": [[0.25, -0.5], [1.0, 2.0]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for dtype, tol in (("F32", 1e-6), ("F16", 1e-3), ("BF16", 2e-2)):
                path = Path(tmp) / f"test_{dtype}.safetensors"
                write_safetensors(path, sample, dtype=dtype, metadata={"format": "pt"})

                header = read_header(path)
                self.assertEqual(header.metadata.get("format"), "pt")
                self.assertEqual(header.tensors["layer.lora_A.weight"].dtype, dtype)
                self.assertEqual(header.tensors["layer.lora_A.weight"].shape, (2, 3))

                _, loaded = read_tensors(path)
                for key, expected in sample.items():
                    actual = loaded[key]
                    for r_idx, row in enumerate(expected):
                        for c_idx, val in enumerate(row):
                            self.assertAlmostEqual(float(actual[r_idx][c_idx]), val, delta=tol)

    def test_bf16_preserves_nan_and_inf_and_header_size_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Test both stdlib list path and NumPy array path, including tricky NaN payloads
            nan_list = [[float("nan"), float("inf"), float("-inf"), 1.5]]
            list_path = Path(tmp) / "nan_list.safetensors"
            write_safetensors(list_path, {"t": nan_list}, dtype="BF16")
            _, loaded_list = read_tensors(list_path)
            self.assertTrue(math.isnan(float(loaded_list["t"][0][0])))
            self.assertTrue(math.isinf(float(loaded_list["t"][0][1])) and float(loaded_list["t"][0][1]) > 0)
            self.assertTrue(math.isinf(float(loaded_list["t"][0][2])) and float(loaded_list["t"][0][2]) < 0)

            # Signaling NaN (0x7F800001) and all-1s NaN (0xFFFFFFFF) must remain NaN, not Inf/0.0
            snan = struct.unpack("<f", struct.pack("<I", 0x7F800001))[0]
            all1_nan = struct.unpack("<f", struct.pack("<I", 0xFFFFFFFF))[0]
            raw_stdlib = _encode_flat_floats([snan, all1_nan], "BF16")
            u16_s, u16_a = struct.unpack("<2H", raw_stdlib)
            self.assertTrue(math.isnan(struct.unpack("<f", struct.pack("<I", u16_s << 16))[0]))
            self.assertTrue(math.isnan(struct.unpack("<f", struct.pack("<I", u16_a << 16))[0]))

            if HAS_NUMPY:
                arr = np.array([0x7F800001, 0x7FFFFFFF, 0xFFFFFFFF], dtype=np.uint32).view(np.float32)
                np_path = Path(tmp) / "nan_np.safetensors"
                write_safetensors(np_path, {"t": arr}, dtype="BF16")
                _, loaded_np = read_tensors(np_path)
                self.assertTrue(bool(np.all(np.isnan(loaded_np["t"]))))

            # Reject headers exceeding the 100 MB safetensors spec cap
            oversized = Path(tmp) / "oversized.safetensors"
            oversized.write_bytes(struct.pack("<Q", MAX_HEADER_SIZE + 1))
            with self.assertRaises(ValueError):
                read_header(oversized)


if __name__ == "__main__":
    unittest.main()

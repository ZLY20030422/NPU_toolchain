import sys
import unittest
from pathlib import Path

import numpy as np
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
MLIR_ROOT = ROOT / "kuiloong-mlir"
sys.path.insert(0, str(MLIR_ROOT / "src" / "Onnxgraph"))
sys.path.insert(0, str(MLIR_ROOT / "src" / "CodeGen"))

from generator import DAGBatchCodeGenerator
from tensor_utils import (
    describe_conv2d_packed_b,
    describe_pw2d_packed_b,
    pack_conv2d_kernel_ic_k_oc,
    pack_conv2d_bias_oc_padded,
    pack_pw1d_kernel_kn_padded,
)


class StaticAlignmentTest(unittest.TestCase):
    @staticmethod
    def _conv_node():
        return helper.make_node(
            "Kui_Conv",
            ["input", "weight", "bias", "scale"],
            ["output"],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        )

    def test_pointwise_pads_small_input_and_output_channels(self):
        out_c, in_c = 7, 3
        values = np.arange(out_c * in_c, dtype=np.int8)
        weight = numpy_helper.from_array(values.reshape(out_c, in_c, 1, 1), "weight")
        node = self._conv_node()
        for attr in node.attribute:
            if attr.name == "pads":
                attr.ints[:] = [0, 0, 0, 0]

        report = describe_pw2d_packed_b(node, "weight", weight, [1, in_c, 5, 9])
        self.assertTrue(report["packable"], report)

        packed = pack_pw1d_kernel_kn_padded(values.tolist(), out_c, in_c)
        self.assertEqual(len(packed), 16 * 16)
        for ic in range(16):
            for oc in range(16):
                expected = int(values[oc * in_c + ic]) if ic < in_c and oc < out_c else 0
                self.assertEqual(packed[ic * 16 + oc], expected)

    def test_conv2d_pads_output_channel_pitch(self):
        out_c, in_c = 18, 5
        values = np.arange(out_c * in_c * 3 * 3, dtype=np.int8)
        weight = numpy_helper.from_array(values.reshape(out_c, in_c, 3, 3), "weight")
        report = describe_conv2d_packed_b(
            self._conv_node(), "weight", weight, [1, in_c, 7, 9]
        )
        self.assertTrue(report["packable"], report)
        no_bias_node = self._conv_node()
        no_bias_node.op_type = "Kui_Conv_NoBias"
        no_bias_report = describe_conv2d_packed_b(
            no_bias_node, "weight", weight, [1, in_c, 7, 9]
        )
        self.assertTrue(no_bias_report["packable"], no_bias_report)
        self.assertEqual(report["packed_bytes"], 32 * in_c * 3 * 3)

        packed = pack_conv2d_kernel_ic_k_oc(values.tolist(), out_c, in_c)
        self.assertEqual(len(packed), report["packed_bytes"])
        padded_bias = pack_conv2d_bias_oc_padded(list(range(out_c)), out_c)
        self.assertEqual(padded_bias[:out_c], list(range(out_c)))
        self.assertEqual(padded_bias[out_c:], [0] * (32 - out_c))
        for ic in range(in_c):
            for kh in range(3):
                for kw in range(3):
                    base = ((ic * 3 + kh) * 3 + kw) * 32
                    for oc in range(32):
                        expected = int(values[((oc * in_c + ic) * 3 + kh) * 3 + kw]) if oc < out_c else 0
                        self.assertEqual(packed[base + oc], expected)

    def test_runtime_buffer_covers_channel_and_width_alignment(self):
        size = DAGBatchCodeGenerator._runtime_tensor_bytes
        self.assertEqual(size([1, 3, 5, 9]), 16 * 5 * 9)
        self.assertEqual(size([1, 17, 5, 31]), max(17 * 5 * 32, 32 * 5 * 31))
        self.assertEqual(size([1, 17, 32, 32]), 32 * 32 * 32)


if __name__ == "__main__":
    unittest.main()


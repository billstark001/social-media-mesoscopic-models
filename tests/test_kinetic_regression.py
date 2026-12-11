"""Contract tests for the independent dual-build comparison, using unittest."""

from __future__ import annotations

import base64
import copy
import math
import struct
import unittest
import zlib

from kinetic_regression import ExactComparison, encode_array, parse_json


class KineticRegressionComparisonTest(unittest.TestCase):
    def compare(self, left, right, path="$"):
        comparison = ExactComparison()
        comparison.compare(left, right, path)
        return comparison

    def test_scalar_signed_zero_is_preserved_even_for_go_integer_token(self):
        self.assertEqual(math.copysign(1, parse_json("-0")), -1)
        self.assertTrue(self.compare(parse_json("-0"), parse_json("0")).errors)
        self.assertFalse(self.compare(parse_json("-0"), -0.0).errors)
        self.assertFalse(self.compare(18446744073709551615, 18446744073709551615).errors)
        self.assertTrue(self.compare(18446744073709551615, 18446744073709551614).errors)

    def test_finite_comparison_does_not_allow_rounding(self):
        self.assertTrue(self.compare(1.0, math.nextafter(1.0, 2.0)).errors)
        self.assertTrue(self.compare(float("nan"), float("nan")).errors)
        self.assertTrue(self.compare(float("inf"), float("inf")).errors)
        with self.assertRaises(ValueError):
            parse_json("NaN")

    def test_array_bits_shapes_and_nan_scope(self):
        positive = encode_array([0.0, 0.2], 2)
        self.assertTrue(self.compare(positive, encode_array([-0.0, 0.2], 2)).errors)
        self.assertTrue(self.compare(positive, encode_array([0.0, 0.2], 1, 2)).errors)
        nan = encode_array([float("nan")], 1)
        self.assertTrue(self.compare(nan, nan, "$.rho").errors)
        for field in ("edge_potential", "final_edge_potential", "native_edge_potential", "final_native_edge_potential"):
            allowed = self.compare(nan, nan, f"$.snapshots.{field}")
            self.assertFalse(allowed.errors)
            self.assertEqual(allowed.permitted_nan_elements, 1)
        self.assertTrue(self.compare(nan, nan, "$.snapshots.native_rho").errors)
        infinity = encode_array([float("inf")], 1)
        self.assertTrue(self.compare(infinity, infinity, "$.edge_potential").errors)

    def test_compression_bytes_are_not_scientific_payload(self):
        expected = encode_array([0.0, 0.2, -0.0], 3)
        actual = copy.deepcopy(expected)
        raw = struct.pack("<3d", 0.0, 0.2, -0.0)
        actual["data"] = base64.b64encode(zlib.compress(raw, 0)).decode("ascii")
        self.assertNotEqual(actual["data"], expected["data"])
        self.assertFalse(self.compare(expected, actual).errors)

    def test_null_omission_booleans_and_metadata_remain_distinct(self):
        self.assertTrue(self.compare({"value": None}, {}).errors)
        self.assertTrue(self.compare(True, 1).errors)
        self.assertTrue(self.compare({"diagnostics": {"backend": "old"}}, {"diagnostics": {"backend": "new"}}).errors)
        self.assertTrue(self.compare({"elapsed_seconds": 1}, {"elapsed_seconds": 2}).errors)

    def test_only_explicit_elapsed_fields_are_ignored(self):
        self.assertFalse(self.compare({"diagnostics": {"elapsed_seconds": 1, "executed_steps": 4}},
                                      {"diagnostics": {"elapsed_seconds": 2, "executed_steps": 4}}).errors)
        self.assertFalse(self.compare({"event": "step_heartbeat", "elapsed_seconds": 1, "step": 3},
                                      {"event": "step_heartbeat", "elapsed_seconds": 9, "step": 3}).errors)
        self.assertTrue(self.compare({"event": "step_heartbeat", "step": 3},
                                     {"event": "step_heartbeat", "step": 4}).errors)



if __name__ == "__main__":
    unittest.main()

"""Wire round trips must retain native support dimensions and input identity."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smp_meso_bindings import build_binary, run_kinetic_batch
from smp_meso_bindings.arrays import encode_float64
from smp_meso_bindings.kinetic_runner import decode_kinetic_response, prepare_kinetic_request
from test_bindings import kinetic_request


class KineticArrayCodecTest(unittest.TestCase):
    def test_atomic_initial_state_is_encoded_without_mutation(self):
        x = np.array([-0.2, 0.1, 0.4])
        m = np.array([0.2, 0.3, 0.5])
        e = 2 * np.outer(m, m)
        request = {"initial": {"type": "atoms", "positions": x, "masses": m, "edge": e}}
        result = prepare_kinetic_request(request)
        self.assertNotIn("probabilities", result["initial"])
        for field in ("positions", "masses", "edge"):
            self.assertEqual(result["initial"][field], encode_float64(request["initial"][field]))
            self.assertIsInstance(request["initial"][field], np.ndarray)
        self.assertEqual(prepare_kinetic_request(result), result)

    def test_native_snapshot_shapes_and_signed_zero_survive_codec(self):
        x = np.array([[-0.0, 0.0, 0.2, 0.3], [-0.1, 0.1, 0.25, 0.4]])
        e = np.arange(32, dtype=float).reshape(2, 4, 4)
        payload = {"result": {"snapshots": {
            "native_positions": encode_float64(x), "native_edge": encode_float64(e),
            "final_native_positions": encode_float64(x[-1]),
            "native_support_count": 4,
        }}}
        original = deepcopy(payload)
        decoded = decode_kinetic_response(payload)["result"]["snapshots"]
        self.assertEqual(decoded["native_positions"].shape, (2, 4))
        self.assertEqual(decoded["native_edge"].shape, (2, 4, 4))
        self.assertEqual(decoded["final_native_positions"].shape, (4,))
        np.testing.assert_array_equal(decoded["native_positions"].view(np.uint64), x.view(np.uint64))
        np.testing.assert_array_equal(decoded["native_edge"], e)
        self.assertEqual(payload, original)


class KineticNativeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.binary = build_binary(
            command_name="kinetic",
            source_root=Path(__file__).resolve().parents[1],
            output_path=Path(cls.temporary.name) / "smp-kinetic",
            backend="purego",
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_atomic_nonproduct_input_reaches_native_snapshots(self):
        item = kinetic_request("atomic-native-round-trip", "random")
        x = np.array([-0.2, 0.1, 0.4])
        m = np.array([0.2, 0.3, 0.5])
        edge = 2 * m[:, None] * (0.75 * np.eye(3) + 0.25 * m[None, :])
        original_x, original_m, original_edge = x.copy(), m.copy(), edge.copy()
        item.update(steps=1, record_every=1, dt=1.0, noise_diffusion=0.0,
                    out_degree=2, confidence_mode="actual_support")
        item["dynamics"].update(opinion_method="measure_moving", influence=0.0, rewiring_rate=0.0)
        item["initial"] = {"type": "atoms", "opinion_min": -1.0, "opinion_max": 1.0,
                           "probabilities": np.empty(0), "positions": x, "masses": m, "edge": edge}
        item["snapshots"] = {
            "record_steps": np.array([0.0, 1.0]),
            **{name: True for name in ("rho", "edge", "velocity", "rewiring_flux", "node_potential", "edge_potential",
                                      "final_rho", "final_edge", "final_node_potential", "final_edge_potential")},
        }
        result = run_kinetic_batch(self.binary, [item])[0]["result"]
        snapshots = result["snapshots"]
        slots = 2 * item["opinion_bins"]
        self.assertEqual(snapshots["native_positions"].shape, (2, slots))
        self.assertEqual(snapshots["native_masses"].shape, (2, slots))
        self.assertEqual(snapshots["native_edge"].shape, (2, slots, slots))
        self.assertEqual(snapshots["final_native_positions"].shape, (slots,))
        self.assertEqual(snapshots["rho"].shape, (2, item["opinion_bins"]))
        np.testing.assert_array_equal(snapshots["native_positions"][0, :3].view(np.uint64), x.view(np.uint64))
        np.testing.assert_array_equal(snapshots["native_masses"][0, :3].view(np.uint64), m.view(np.uint64))
        np.testing.assert_array_equal(snapshots["native_edge"][0, :3, :3].copy().view(np.uint64), edge.view(np.uint64))
        self.assertEqual(result["diagnostics"]["moving"]["representation_version"], "moving_moment_v1")
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(m, original_m)
        np.testing.assert_array_equal(edge, original_edge)


if __name__ == "__main__":
    unittest.main()

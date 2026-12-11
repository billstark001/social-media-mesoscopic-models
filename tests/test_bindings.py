from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path

import numpy as np

from smp_meso_bindings import (
    build_binary,
    decode_float64,
    encode_float64,
    print_progress,
    run_kinetic_batch,
    run_kinetic_batch_parallel,
    run_lifted_batch,
    run_lifted_batch_parallel,
)


def request(request_id: str, layer: str, seed: int) -> dict[str, object]:
    return {
        "request_id": request_id,
        "layer": layer,
        "population": 30,
        "opinion_bins": 5,
        "out_degree": 3,
        "recommendation_count": 2,
        "max_steps": 3,
        "paths": 2,
        "interval_paths": 1,
        "ambiguity_samples": 2,
        "confidence_level": 0.95,
        "workers": 1,
        "seed": seed,
        "major_cluster_mass": 0.05,
        "terminal_position_resolution": 0.0,
        "terminal_mass_resolution": 0.0,
        "dynamics": {
            "type": "hk",
            "tolerance": 0.45,
            "influence": 0.05,
            "rewiring_rate": 0.02,
        },
        "recommender": {
            "type": "random",
            "steepness": 0.0,
            "random_ratio": 0.0,
            "opinion_tolerance": 0.4,
            "noise_std": 0.0,
            "noise_quadrature_points": 1,
        },
        "initial": {
            "type": "uniform",
            "opinion_min": -1.0,
            "opinion_max": 1.0,
            "probabilities": [],
        },
        "resolution": {
            "score_max": 5,
            "availability_bins": 3,
            "component_size_bins": 3,
            "opinion_quadrature_points": 1,
            "opinion_quadrature_rule": "unit_variance_quantile",
        },
        "closure": {
            "motif_relaxation": 0.2,
            "histogram_relaxation": 0.2,
            "candidate_relaxation": 0.2,
            "topology_relaxation": 0.2,
        },
        "fast_slow": {
            "mode": "unsplit",
            "ratio_threshold": 10.0,
            "max_substeps": 50,
            "zero_event_batches": 3,
            "residual_tolerance": 1e-12,
            "zero_event_residual": 0.25,
        },
        "ambiguity": {
            "eligibility_correlation_radius": 0.2,
            "score_availability_radius": 0.2,
            "motif_persistence_radius": 0.2,
            "bridge_bias_radius": 0.2,
            "component_mix_radius": 0.2,
        },
    }


def kinetic_request(request_id: str, recommender: str) -> dict[str, object]:
    return {
        "request_id": request_id,
        "population": 500,
        "opinion_bins": 7,
        "out_degree": 4,
        "recommendation_count": 3,
        "steps": 4,
        "record_every": 2,
        "dt": 0.1,
        "noise_diffusion": 0.001,
        "confidence_mode": "cell_average",
        "dynamics": {
            "type": "hk",
            "opinion_method": "fokker_planck",
            "tolerance": 0.45,
            "influence": 0.1,
            "rewiring_rate": 0.05,
        },
        "recommender": {
            "type": recommender,
            "steepness": 2.0,
            "random_ratio": 0.1,
            "opinion_tolerance": 0.4,
        },
        "initial": {
            "type": "uniform",
            "opinion_min": -1.0,
            "opinion_max": 1.0,
            "probabilities": np.empty(0),
        },
        "resolution": {
            "opinion_quadrature_points": 5,
            "opinion_quadrature_rule": "unit_variance_quantile",
            "confidence_quadrature_points": 5,
            "score_max": 20,
            "distance_grid_size": 64,
        },
        "observables": {
            "polarization": True,
            "subjective": True,
            "homophily": True,
            "homophily_raw": True,
            "node_energy": True,
            "edge_energy": True,
            "pathway": True,
            "polarization_first_passage": True,
            "homophily_first_passage": True,
            "polarization_threshold": 0.2,
            "homophily_threshold": 0.2,
            "minimum_bandwidth": 0.01,
            "objective_effective_samples": 10_000,
        },
        "snapshots": {
            "record_steps": np.empty(0),
            "rho": False,
            "edge": False,
            "velocity": False,
            "rewiring_flux": False,
            "node_potential": False,
            "edge_potential": False,
            "final_rho": False,
            "final_edge": False,
            "final_node_potential": False,
            "final_edge_potential": False,
        },
        "stopping": {
            "mode": "fixed_steps",
            "minimum_steps": 0,
            "check_every": 1,
            "patience_steps": 1,
            "state_l1_tolerance": 0.0,
            "energy_absolute_tolerance": 0.0,
            "energy_relative_tolerance": 0.0,
        },
    }


class BindingsIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.lifted_binary = build_binary(
            command_name="lifted",
            source_root=Path(__file__).resolve().parents[1],
            output_path=Path(cls.temporary.name) / "smp-lifted",
            backend="purego",
        )
        cls.kinetic_binary = build_binary(
            command_name="kinetic",
            source_root=Path(__file__).resolve().parents[1],
            output_path=Path(cls.temporary.name) / "smp-kinetic",
            backend="purego",
        )
        cls.scheduler_binary = Path(cls.temporary.name) / "batch-scheduler"
        subprocess.run(
            [
                "go",
                "build",
                "-o",
                str(cls.scheduler_binary),
                str(Path(__file__).with_name("testdata") / "scheduler_fixture.go"),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_streamed_and_parallel_results_are_identical_and_ordered(self) -> None:
        requests = [request("one", "base", 11), request("two", "topology", 12)]
        single_events: list[dict[str, object]] = []
        single = run_lifted_batch(
            self.lifted_binary,
            requests,
            progress=single_events.append,
            progress_step_interval=1,
        )
        parallel_events: list[dict[str, object]] = []
        parallel = run_lifted_batch_parallel(
            self.lifted_binary,
            requests,
            2,
            progress=parallel_events.append,
            progress_step_interval=1,
        )
        self.assertEqual([item["request_id"] for item in parallel], ["one", "two"])
        for left, right in zip(single, parallel, strict=True):
            self.assertEqual(left["result"]["point"], right["result"]["point"])
            self.assertEqual(left["result"]["interval"], right["result"]["interval"])
        self.assertTrue(
            any(event["event"] == "path_heartbeat" for event in single_events)
        )
        self.assertEqual({event["process_index"] for event in parallel_events}, {1, 2})
        self.assertEqual(
            {
                event["request_index"]
                for event in parallel_events
                if event["event"] == "request_started"
            },
            {1, 2},
        )

    def test_quiet_batch_does_not_require_progress(self) -> None:
        item = request("quiet", "base", 13)
        response = run_lifted_batch(self.lifted_binary, [deepcopy(item)])[0]
        self.assertEqual(response["request_id"], "quiet")
        self.assertAlmostEqual(sum(response["result"]["point"]["probabilities"]), 1.0)

    def test_parallel_scheduler_assigns_next_request_to_free_process(self) -> None:
        with tempfile.TemporaryDirectory() as gate_directory:
            gate = str(Path(gate_directory) / "release-slow")
            # The slow request cannot finish until all three fast requests
            # have reached the free process, independent of process startup.
            requests = [
                {"request_id": "slow", "wait_for": gate, "wait_timeout_ms": 10_000},
                {"request_id": "fast-1"},
                {"request_id": "fast-2"},
                {"request_id": "fast-3", "release": gate},
            ]
            events: list[dict[str, object]] = []
            responses = run_lifted_batch_parallel(
                self.scheduler_binary, requests, 2, progress=events.append
            )
        self.assertEqual(
            [response["request_id"] for response in responses],
            [request["request_id"] for request in requests],
        )
        started = [event for event in events if event["event"] == "request_started"]
        assignments = Counter(int(event["process_index"]) for event in started)
        self.assertEqual(sorted(assignments.values()), [1, 3])
        self.assertEqual(
            {event["request_id"]: event["request_index"] for event in started},
            {"slow": 1, "fast-1": 2, "fast-2": 3, "fast-3": 4},
        )

    def test_scheduler_fixture_reports_unreleased_gate(self) -> None:
        with tempfile.TemporaryDirectory() as gate_directory:
            completed = subprocess.run(
                [str(self.scheduler_binary), "batch"],
                input=json.dumps(
                    {
                        "request_id": "blocked",
                        "wait_for": str(Path(gate_directory) / "never-released"),
                        "wait_timeout_ms": 20,
                    }
                ) + "\n",
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(completed.stdout, "")
        self.assertIn("timed out waiting for gate", completed.stderr)

    def test_progress_printer_includes_process_and_failure_detail(self) -> None:
        output = StringIO()
        with redirect_stderr(output):
            print_progress(
                {
                    "event": "request_failed",
                    "request_id": "broken",
                    "request_index": 2,
                    "request_total": 4,
                    "process_index": 1,
                    "process_total": 2,
                    "message": "numerical invariant failed",
                }
            )
        rendered = output.getvalue()
        self.assertIn("[2/4 p1]", rendered)
        self.assertIn("numerical invariant failed", rendered)

    def test_binary_array_codec_round_trip(self) -> None:
        values = np.asarray([[0.25, 0.75], [1.5, -2.0]], dtype=float)
        encoded = encode_float64(values)
        self.assertNotIsInstance(encoded["data"], list)
        np.testing.assert_array_equal(decode_float64(encoded), values)

    def test_kinetic_runner_decodes_scalar_series_and_preserves_order(self) -> None:
        requests = [
            kinetic_request("kinetic-l0", "structure_random_l0"),
            kinetic_request("kinetic-l1", "structure_random_l1"),
        ]
        responses = run_kinetic_batch_parallel(
            self.kinetic_binary, requests, 2
        )
        self.assertEqual(
            [response["request_id"] for response in responses],
            ["kinetic-l0", "kinetic-l1"],
        )
        for response in responses:
            series = response["result"]["series"]
            self.assertIsInstance(series["time"], np.ndarray)
            self.assertEqual(series["time"].shape, (3,))
            self.assertNotIn("rho", series)
            self.assertNotIn("edge", series)

    def test_kinetic_single_process_emits_step_progress(self) -> None:
        events: list[dict[str, object]] = []
        response = run_kinetic_batch(
            self.kinetic_binary,
            [kinetic_request("kinetic-progress", "random")],
            progress=events.append,
            progress_step_interval=1,
        )[0]
        self.assertEqual(response["request_id"], "kinetic-progress")
        self.assertTrue(any(event["event"] == "step_heartbeat" for event in events))

    def test_kinetic_snapshot_fields_are_binary_decoded_on_request(self) -> None:
        item = kinetic_request("kinetic-snapshots", "structure_random_l0")
        item["snapshots"] = {
            "record_steps": np.asarray([0, 2, 4], dtype=float),
            "rho": True,
            "edge": True,
            "velocity": True,
            "rewiring_flux": False,
            "node_potential": True,
            "edge_potential": True,
            "final_rho": True,
            "final_edge": True,
            "final_node_potential": True,
            "final_edge_potential": True,
        }
        response = run_kinetic_batch(self.kinetic_binary, [item])[0]
        snapshots = response["result"]["snapshots"]
        self.assertEqual(snapshots["time"].shape, (3,))
        self.assertEqual(snapshots["rho"].shape, (3, 7))
        self.assertEqual(snapshots["edge"].shape, (3, 7, 7))
        self.assertEqual(snapshots["velocity"].shape, (3, 7))
        self.assertEqual(snapshots["node_potential"].shape, (3, 7))
        self.assertEqual(snapshots["edge_potential"].shape, (3, 7))
        self.assertNotIn("rewiring_flux", snapshots)
        self.assertEqual(snapshots["final_rho"].shape, (7,))
        self.assertEqual(snapshots["final_edge"].shape, (7, 7))
        self.assertEqual(snapshots["final_node_potential"].shape, (7,))
        self.assertEqual(snapshots["final_edge_potential"].shape, (7,))


if __name__ == "__main__":
    unittest.main()

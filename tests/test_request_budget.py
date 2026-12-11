"""Per-request budgets must survive all public runners and CLI input modes."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from smp_meso_bindings import (
    build_binary,
    make_transfer_request,
    run_kinetic_batch,
    run_lifted_batch,
    run_transfer_batch,
)
from smp_meso_bindings.kinetic_runner import prepare_kinetic_request
from smp_meso_bindings.transfer_runner import prepare_transfer_request
from test_bindings import kinetic_request, request as lifted_request
from test_transfer_bindings import request as transfer_request


def cases():
    lifted = lifted_request("budget-lifted", "base", 7)
    lifted.update(max_steps=1, paths=1, interval_paths=1, ambiguity_samples=1)
    kinetic = kinetic_request("budget-kinetic", "random")
    kinetic.update(steps=1, record_every=1)
    transfer = transfer_request()
    transfer.update(max_steps=1, workers=1)
    transfer["snapshots"]["record_steps"] = np.array([0, 1])
    transfer["variants"] = [{"layer": "base", "evolution": "deterministic"}]
    transfer["seeds"] = transfer["seeds"][:1]
    return (
        ("lifted", lifted, run_lifted_batch, deepcopy),
        ("kinetic", kinetic, run_kinetic_batch, prepare_kinetic_request),
        ("transfer", transfer, run_transfer_batch, prepare_transfer_request),
    )


class RequestBudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.binaries = {
            kind: build_binary(
                command_name=kind,
                source_root=Path(__file__).resolve().parents[1],
                output_path=Path(cls.temporary.name) / ("smp-" + kind),
                backend="purego",
            )
            for kind in ("lifted", "kinetic", "transfer")
        }

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_jsonl_request_isolation_and_python_forwarding(self):
        for kind, request, run_batch, _ in cases():
            with self.subTest(kind=kind):
                low, raised, default = (deepcopy(request) for _ in range(3))
                low["request_id"], raised["request_id"], default["request_id"] = "low", "raised", "default"
                low["max_request_working_set_bytes"] = 1
                raised["max_request_working_set_bytes"] = 1 << 30
                responses = run_batch(self.binaries[kind], [low, raised, default], check=False)
                self.assertEqual([r["request_id"] for r in responses], ["low", "raised", "default"])
                self.assertIn("limit is 1 bytes", responses[0]["error"])
                self.assertIn("result", responses[1])
                self.assertIn("result", responses[2])
                self.assertNotIn("max_request_working_set_bytes", request)

    def test_cli_inline_stdin_and_file_inputs(self):
        for kind, request, _, prepare in cases():
            request["max_request_working_set_bytes"] = 1 << 30
            text = json.dumps(prepare(request), separators=(",", ":"))
            path = Path(self.temporary.name) / (kind + ".json")
            path.write_text(text)
            for argument in (text, "-", "@" + str(path)):
                with self.subTest(kind=kind, mode=argument[:1]):
                    result = subprocess.run(
                        [str(self.binaries[kind]), "run", argument],
                        input=text if argument == "-" else None,
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    self.assertIn("result", json.loads(result.stdout))

    def test_transfer_conversion_preserves_optional_budget(self):
        lifted = lifted_request("copy-budget", "base", 7)
        lifted["max_request_working_set_bytes"] = 1 << 30
        native = transfer_request()
        converted = make_transfer_request(
            lifted, variants=native["variants"], seeds=native["seeds"], snapshots=native["snapshots"],
        )
        self.assertEqual(converted["max_request_working_set_bytes"], 1 << 30)
        converted["max_request_working_set_bytes"] = 1
        self.assertEqual(lifted["max_request_working_set_bytes"], 1 << 30)


if __name__ == "__main__":
    unittest.main()

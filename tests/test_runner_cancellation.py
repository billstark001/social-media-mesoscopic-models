"""Cancellation must stop all native workers before waiting for their threads."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from smp_meso_bindings import runner_utils as runner


class RunnerCancellationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.binary = self.root / "fake-solver"
        self.binary.write_text(
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            f"root = Path({str(self.root)!r})\n"
            "(root / (str(os.getpid()) + '.pid')).touch()\n"
            "for line in sys.stdin:\n"
            "    item = json.loads(line)\n"
            "    if item.get('progress'):\n"
            "        print(json.dumps(item.get('progress_event', {'event': 'started'})), file=sys.stderr, flush=True)\n"
            "    if item['mode'] == 'closed_stdout':\n"
            "        if os.name == 'nt':\n"
            "            import ctypes\n"
            "            kernel = ctypes.WinDLL('kernel32', use_last_error=True)\n"
            "            kernel.GetStdHandle.restype = ctypes.c_void_p\n"
            "            kernel.CloseHandle.argtypes = (ctypes.c_void_p,)\n"
            "            kernel.CloseHandle(kernel.GetStdHandle(-11))\n"
            "        os.close(1)\n"
            "        time.sleep(30)\n"
            "    if item['mode'] == 'sleep': time.sleep(30)\n"
            "    if item['mode'] == 'interrupt':\n"
            "        deadline = time.monotonic() + 5\n"
            "        while len(list(root.glob('*.pid'))) < item.get('children', 1) and time.monotonic() < deadline: time.sleep(.01)\n"
            "        sys.exit(130)\n"
            "    print(json.dumps({'request_id': item['request_id']}), flush=True)\n"
        )
        self.binary.chmod(0o755)
        self.children = []
        original = subprocess.Popen

        def launch(command, **kwargs):
            child = original([sys.executable, *command], **kwargs)
            self.children.append(child)
            return child

        self.launcher = patch.object(runner.subprocess, "Popen", launch)
        self.launcher.start()

    def tearDown(self):
        self.launcher.stop()
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.wait()
        self.temporary.cleanup()

    def parallel(self, requests, *, progress=None):
        return runner.run_parallel_processes(self.binary, requests, 2, check=True,
                                             environment=None, progress=progress, progress_step_interval=0)

    def assertStopped(self, started):
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(self.children)
        self.assertTrue(all(child.poll() is not None for child in self.children))

    def test_interrupt_codes_preserve_cancellation(self):
        for code in (-2, -15, 130, 143, 3221225786, -1073741510):
            with self.subTest(returncode=code), self.assertRaises(KeyboardInterrupt):
                runner.parse_responses("", "", 1, code)
        with self.assertRaises(RuntimeError):
            runner.parse_responses("", "failure", 1, 1)

    def test_later_worker_interrupt_stops_earlier_blocked_worker(self):
        started = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            self.parallel([dict(request_id="blocked", mode="sleep"),
                           dict(request_id="interrupted", mode="interrupt", children=2)])
        self.assertStopped(started)

    def test_coordinator_interrupt_cancels_children_before_executor_shutdown(self):
        original = runner.wait

        def interrupted(*args, **kwargs):
            if len(list(self.root.glob("*.pid"))) == 2:
                raise KeyboardInterrupt("parent stopped")
            return original(*args, **kwargs)

        started = time.monotonic()
        with patch.object(runner, "wait", interrupted), self.assertRaisesRegex(KeyboardInterrupt, "parent stopped"):
            self.parallel([dict(request_id=str(i), mode="sleep") for i in range(4)])
        self.assertEqual(len(self.children), 2)
        self.assertStopped(started)

    def test_callback_errors_cancel_streaming_and_parallel_children(self):
        for error in (KeyboardInterrupt("callback stopped"), json.JSONDecodeError("callback stopped", "", 0)):
            def interrupted(event):
                raise error

            for parallel in (False, True):
                with self.subTest(parallel=parallel, error=type(error)):
                    started = time.monotonic()
                    requests = [dict(request_id=str(i), mode="sleep", progress=True)
                                for i in range(2 if parallel else 1)]
                    with self.assertRaisesRegex(type(error), "callback stopped"):
                        if parallel:
                            self.parallel(requests, progress=interrupted)
                        else:
                            runner.run_batch_process(self.binary, requests, check=True, environment=None,
                                                     progress=interrupted, progress_step_interval=0)
                    self.assertStopped(started)

    def test_callback_interrupt_during_large_stdin_write_is_preserved(self):
        def interrupted(event):
            raise KeyboardInterrupt("callback stopped while writing")

        started = time.monotonic()
        requests = [dict(request_id="first", mode="sleep", progress=True),
                    dict(request_id="large", mode="response", blob="x" * (2 << 20))]
        with self.assertRaisesRegex(KeyboardInterrupt, "callback stopped while writing"):
            runner.run_batch_process(self.binary, requests, check=True, environment=None,
                                     progress=interrupted, progress_step_interval=0)
        self.assertStopped(started)

    def test_batch_transport_preserves_native_interrupt(self):
        for progress in (None, lambda event: None):
            with self.subTest(progress=progress), self.assertRaises(KeyboardInterrupt):
                runner.run_batch_process(self.binary, [dict(request_id="interrupt", mode="interrupt")],
                                         check=True, environment=None, progress=progress, progress_step_interval=0)

    def test_successful_parallel_results_preserve_request_order(self):
        requests = [dict(request_id=str(i), mode="response") for i in range(7)]
        self.assertEqual(self.parallel(requests), [{"request_id": str(i)} for i in range(7)])

    def test_stdout_eof_without_exit_cannot_block_cleanup(self):
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "ended before"):
            self.parallel([dict(request_id="closed", mode="closed_stdout"),
                           dict(request_id="blocked", mode="sleep")])
        self.assertStopped(started)

    def test_malformed_progress_propagates_reader_error_and_cancels(self):
        for event in ([], {"batch_index": "invalid"}):
            with self.subTest(event=event):
                started = time.monotonic()
                with self.assertRaises((AttributeError, ValueError)):
                    self.parallel([dict(request_id="bad-progress", mode="sleep", progress=True, progress_event=event),
                                   dict(request_id="blocked", mode="sleep")], progress=lambda item: None)
                self.assertStopped(started)


if __name__ == "__main__":
    unittest.main()

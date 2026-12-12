"""Cancellation must stop all native workers before waiting for their threads."""

from concurrent.futures import ALL_COMPLETED, wait as wait_for_futures
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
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

    def assertOrderedCancellationOrigin(self, origin, parent_interrupt=None):
        """Order failure, stop, late launch and cleanup without timing sleeps."""
        origin_cleanup = threading.Event()
        release_cleanup = threading.Event()
        original_executor = runner.ThreadPoolExecutor
        original_terminate = runner._terminate_process
        coordinator = threading.current_thread()

        class OrderedExecutor:
            def __init__(self, *args, **kwargs):
                self.executor = original_executor(*args, **kwargs)

            def submit(self, fn, index):
                def invoke():
                    if index == 1 and not origin_cleanup.wait(3):
                        raise AssertionError("origin cleanup was not reached")
                    return fn(index)
                return self.executor.submit(invoke)

            def shutdown(self, **kwargs):
                return self.executor.shutdown(**kwargs)

        def terminate(process):
            if threading.current_thread().name.startswith("smp-go_0"):
                # The origin worker has set stop but cannot finish its Future
                # before the late worker reports its derived cancellation.
                origin_cleanup.set()
                if not release_cleanup.wait(3):
                    raise AssertionError("coordinator did not cancel children")
            elif threading.current_thread() is coordinator:
                release_cleanup.set()
            return original_terminate(process)

        def callback(event):
            raise origin

        def interrupted_wait(*args, **kwargs):
            # Ensure a worker error already exists when the user interrupts.
            if not origin_cleanup.wait(3):
                raise AssertionError("origin cleanup was not reached")
            raise parent_interrupt

        started = time.monotonic()
        caught = None
        try:
            with (
                patch.object(runner, "ThreadPoolExecutor", OrderedExecutor),
                patch.object(runner, "_terminate_process", terminate),
            ):
                extra = patch.object(runner, "wait", interrupted_wait) if parent_interrupt is not None else None
                if extra is not None:
                    extra.start()
                try:
                    self.parallel([dict(request_id="origin", mode="sleep", progress=True),
                                   dict(request_id="late", mode="sleep")], progress=callback)
                except BaseException as error:
                    caught = error
                finally:
                    if extra is not None:
                        extra.stop()
        finally:
            release_cleanup.set()
        self.assertIs(caught, parent_interrupt if parent_interrupt is not None else origin)
        self.assertStopped(started)

    def test_late_launch_cancellation_preserves_original_callback_error(self):
        class FalseyError(ValueError):
            def __bool__(self):
                return False

        for error in (ValueError("original callback failure"), SystemExit("original callback exit"),
                      FalseyError("falsey callback failure")):
            with self.subTest(error=type(error)):
                self.assertOrderedCancellationOrigin(error)

    def test_coordinator_interrupt_takes_priority_over_recorded_worker_error(self):
        self.assertOrderedCancellationOrigin(ValueError("worker failed first"),
                                            KeyboardInterrupt("parent stopped"))

    def test_launch_error_precedes_later_callback_failure(self):
        first_launch_failed = threading.Event()
        local = threading.local()
        origin = OSError("first worker launch failed")
        later = ValueError("later worker callback failed")
        original_executor = runner.ThreadPoolExecutor

        class OrderedExecutor:
            def __init__(self, *args, **kwargs):
                self.executor = original_executor(*args, **kwargs)

            def submit(self, fn, index):
                def invoke():
                    local.index = index
                    if index == 1 and not first_launch_failed.wait(1):
                        raise AssertionError("first launch was not attempted")
                    return fn(index)
                return self.executor.submit(invoke)

            def shutdown(self, **kwargs):
                return self.executor.shutdown(**kwargs)

        class FakeProcess:
            def __init__(self):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO('{"request_id":"second"}\n')
                self.stderr = io.StringIO('{"event":"started"}\n')

            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass
            def kill(self): pass

        def launch(*args, **kwargs):
            if local.index == 0:
                first_launch_failed.set()
                raise origin
            return FakeProcess()

        def callback(event):
            raise later

        def collect_both(futures, **kwargs):
            return wait_for_futures(futures, timeout=1, return_when=ALL_COMPLETED)

        caught = None
        with (
            patch.object(runner, "binary_path", return_value="/in-memory/fake"),
            patch.object(runner, "ThreadPoolExecutor", OrderedExecutor),
            patch.object(runner, "wait", collect_both),
            patch.object(runner.subprocess, "Popen", launch),
        ):
            try:
                self.parallel([dict(request_id="first"), dict(request_id="second")], progress=callback)
            except BaseException as error:
                caught = error
        self.assertIs(caught, origin)

    def test_reader_start_failure_terminates_child_and_closes_pipes(self):
        class FakeProcess:
            def __init__(self):
                self.stdin, self.stdout, self.stderr = io.StringIO(), io.StringIO(), io.StringIO()
                self.returncode = None

            def poll(self): return self.returncode
            def wait(self, timeout=None): return self.returncode
            def terminate(self): self.returncode = -15
            def kill(self): self.returncode = -9

        process = FakeProcess()
        origin = RuntimeError("cannot start reader thread")
        original_start = threading.Thread.start

        def start(thread):
            if thread.name.startswith("smp-progress-"):
                raise origin
            return original_start(thread)

        caught = None
        with (
            patch.object(runner, "binary_path", return_value="/in-memory/fake"),
            patch.object(runner.subprocess, "Popen", return_value=process),
            patch.object(threading.Thread, "start", start),
        ):
            try:
                runner.run_parallel_processes("ignored", [dict(request_id="first")], 1,
                                              check=True, environment=None, progress=None, progress_step_interval=0)
            except BaseException as error:
                caught = error
        self.assertIs(caught, origin)
        self.assertIsNotNone(process.poll())
        self.assertTrue(process.stdin.closed)
        self.assertTrue(process.stdout.closed)
        self.assertTrue(process.stderr.closed)

    def test_streaming_reader_start_failure_cleans_partial_setup(self):
        class FakeProcess:
            def __init__(self):
                self.stdin, self.stdout, self.stderr = io.StringIO(), io.StringIO(), io.StringIO()
                self.returncode = None

            def poll(self): return self.returncode
            def wait(self, timeout=None): return self.returncode
            def terminate(self): self.returncode = -15
            def kill(self): self.returncode = -9

        for failing_name in ("smp-stdout", "smp-progress"):
            with self.subTest(reader=failing_name):
                process = FakeProcess()
                origin = RuntimeError("cannot start " + failing_name)
                original_start = threading.Thread.start
                original_join = threading.Thread.join
                joins = []

                def start(thread):
                    if thread.name == failing_name:
                        raise origin
                    return original_start(thread)

                def join(thread, *args, **kwargs):
                    joins.append(thread.name)
                    return original_join(thread, *args, **kwargs)

                caught = None
                with (
                    patch.object(runner.subprocess, "Popen", return_value=process),
                    patch.object(threading.Thread, "start", start),
                    patch.object(threading.Thread, "join", join),
                ):
                    try:
                        runner.run_batch_process(self.binary, [dict(request_id="first")],
                                                 check=True, environment=None,
                                                 progress=lambda event: None, progress_step_interval=0)
                    except BaseException as error:
                        caught = error
                self.assertIs(caught, origin)
                self.assertIsNotNone(process.poll())
                self.assertTrue(process.stdin.closed)
                self.assertTrue(process.stdout.closed)
                self.assertTrue(process.stderr.closed)
                self.assertEqual(joins, [] if failing_name == "smp-stdout" else ["smp-stdout"])


if __name__ == "__main__":
    unittest.main()

"""Process and JSONL utilities shared by the lifted and kinetic runners."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

ProgressCallback = Callable[[dict[str, Any]], None]


def _check_interrupted(returncode: int | None) -> None:
    # Preserve POSIX signals, shell exit statuses and both representations of
    # Windows STATUS_CONTROL_C_EXIT when native code sees Ctrl+C first.
    if returncode in (-signal.SIGINT, -signal.SIGTERM, 128 + signal.SIGINT,
                      128 + signal.SIGTERM, 0xC000013A, 0xC000013A - (1 << 32)):
        raise KeyboardInterrupt(f"Go batch interrupted ({returncode})")


def _terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class BatchExecutionError(RuntimeError):
    """One or more Go requests returned a structured error."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        failures = [item for item in responses if item.get("error")]
        super().__init__(
            "; ".join(
                f"{item.get('request_id', '<unknown>')}: {item['error']}"
                for item in failures
            )
        )


class _BatchCancelled(Exception):
    """A worker skipped after another worker's recorded failure."""


def binary_path(binary_path: os.PathLike[str] | str) -> str:
    path = Path(binary_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if not os.access(path, os.X_OK):
        raise PermissionError(f"binary is not executable: {path}")
    return str(path)


def payload(requests: list[Mapping[str, Any]]) -> str:
    return "".join(
        json.dumps(dict(request), separators=(",", ":"), allow_nan=False) + "\n"
        for request in requests
    )


def validate_progress(
    progress: ProgressCallback | None, progress_step_interval: int
) -> None:
    if progress_step_interval < 0:
        raise ValueError("progress_step_interval must be nonnegative")
    if progress is None and progress_step_interval != 0:
        raise ValueError("progress_step_interval requires a progress callback")


def process_environment(environment: Mapping[str, str] | None) -> dict[str, str]:
    result = dict(os.environ)
    if environment:
        result.update(environment)
    return result


def check_responses(
    responses: list[dict[str, Any]], check: bool
) -> list[dict[str, Any]]:
    if check and any(response.get("error") for response in responses):
        raise BatchExecutionError(responses)
    return responses


def parse_responses(
    stdout: str, stderr: str, expected: int, returncode: int
) -> list[dict[str, Any]]:
    _check_interrupted(returncode)
    if returncode != 0:
        raise RuntimeError(f"Go batch exited with {returncode}: {stderr.strip()}")
    responses = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    if len(responses) != expected:
        raise RuntimeError(f"expected {expected} responses, received {len(responses)}")
    return responses


def _quiet_batch(
    binary: str,
    requests: list[Mapping[str, Any]],
    environment: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    completed = subprocess.run(
        [binary, "batch"],
        input=payload(requests),
        text=True,
        capture_output=True,
        env=process_environment(environment),
        check=False,
    )
    return parse_responses(
        completed.stdout, completed.stderr, len(requests), completed.returncode
    )


def _streaming_batch(
    binary: str,
    requests: list[Mapping[str, Any]],
    environment: Mapping[str, str] | None,
    progress: ProgressCallback,
    progress_step_interval: int,
) -> list[dict[str, Any]]:
    command = [binary, "batch", "--progress", "jsonl"]
    if progress_step_interval:
        command.extend(["--progress-step-interval", str(progress_step_interval)])
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=process_environment(environment),
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    callback_errors: list[BaseException] = []
    stdout_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None

    try:
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None
        stdout, stderr = process.stdout, process.stderr

        def read_stdout() -> None:
            stdout_lines.extend(stdout)

        def read_stderr() -> None:
            for line in stderr:
                stderr_lines.append(line)
                if callback_errors:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    progress(item)
                except BaseException as error:
                    callback_errors.append(error)
                    _terminate_process(process)

        stdout_thread = threading.Thread(target=read_stdout, name="smp-stdout")
        stderr_thread = threading.Thread(target=read_stderr, name="smp-progress")
        stdout_thread.start()
        stderr_thread.start()
        process.stdin.write(payload(requests))
        process.stdin.close()
        while True:
            try:
                returncode = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        _terminate_process(process)
        # A callback can terminate the child while a large stdin payload is
        # still being written. Preserve that original cancellation/error
        # rather than exposing the resulting BrokenPipeError.
        if callback_errors:
            raise callback_errors[0]
        raise
    finally:
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        for reader in (stdout_thread, stderr_thread):
            if reader is not None and reader.ident is not None:
                reader.join()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
    if callback_errors:
        raise callback_errors[0]
    return parse_responses(
        "".join(stdout_lines), "".join(stderr_lines), len(requests), returncode
    )


def run_batch_process(
    binary_path_value: os.PathLike[str] | str,
    requests: Iterable[Mapping[str, Any]],
    *,
    check: bool,
    environment: Mapping[str, str] | None,
    progress: ProgressCallback | None,
    progress_step_interval: int,
) -> list[dict[str, Any]]:
    request_list = list(requests)
    if not request_list:
        return []
    validate_progress(progress, progress_step_interval)
    binary = binary_path(binary_path_value)
    if progress is None:
        responses = _quiet_batch(binary, request_list, environment)
    else:
        total = len(request_list)

        def enrich(event: dict[str, Any]) -> None:
            item = dict(event)
            item["request_index"] = int(item.get("batch_index", 0))
            item["request_total"] = total
            item["process_index"] = 1
            item["process_total"] = 1
            progress(item)

        responses = _streaming_batch(
            binary, request_list, environment, enrich, progress_step_interval
        )
    return check_responses(responses, check)


def run_parallel_processes(
    binary_path_value: os.PathLike[str] | str,
    requests: Iterable[Mapping[str, Any]],
    processes: int,
    *,
    check: bool,
    environment: Mapping[str, str] | None,
    progress: ProgressCallback | None,
    progress_step_interval: int,
) -> list[dict[str, Any]]:
    request_list = list(requests)
    if not request_list:
        return []
    if processes < 1 or processes > len(request_list):
        raise ValueError("processes must be in [1, number of requests]")
    validate_progress(progress, progress_step_interval)
    binary = binary_path(binary_path_value)
    pending: queue.Queue[tuple[int, Mapping[str, Any]]] = queue.Queue()
    # Reserve one request per process before dynamic scheduling. A fast first
    # child must not drain the queue while another child is still launching.
    for index, request in enumerate(request_list[processes:], start=processes):
        pending.put((index, request))
    ordered: list[dict[str, Any] | None] = [None] * len(request_list)
    callback_lock = threading.Lock()
    stop = threading.Event()
    process_lock = threading.Lock()
    active: set[subprocess.Popen] = set()
    failure_lock = threading.Lock()
    worker_failures: list[BaseException] = []

    def record_worker_failure(error: BaseException) -> None:
        # Save the origin before stop can let a different worker finish first.
        # Never hold this lock while terminating or waiting for native children.
        with failure_lock:
            if not worker_failures:
                worker_failures.append(error)

    def first_worker_failure() -> BaseException | None:
        with failure_lock:
            return worker_failures[0] if worker_failures else None

    def cancel_active() -> None:
        stop.set()
        with process_lock:
            children = list(active)
        for child in children:
            _terminate_process(child)

    def worker(process_index: int) -> list[tuple[int, dict[str, Any]]]:
        process: subprocess.Popen | None = None
        stderr_thread: threading.Thread | None = None
        errors: list[BaseException] = []
        completed: list[tuple[int, dict[str, Any]]] = []
        try:
            command = [binary, "batch"]
            if progress is not None:
                command.extend(["--progress", "jsonl"])
                if progress_step_interval:
                    command.extend(
                        ["--progress-step-interval", str(progress_step_interval)]
                    )
            with process_lock:
                if stop.is_set():
                    raise _BatchCancelled("Go batch cancelled")
                try:
                    process = subprocess.Popen(
                        command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                        env=process_environment(environment),
                    )
                except BaseException as error:
                    # Record launch failures before releasing the launch lock;
                    # a later launch must not replace their original cause.
                    record_worker_failure(error)
                    stop.set()
                    raise
                active.add(process)
            assert process.stdin is not None
            assert process.stdout is not None
            assert process.stderr is not None
            stderr = process.stderr
            stderr_lines: list[str] = []
            local_to_global: dict[int, int] = {}
            mapping_lock = threading.Lock()

            def read_progress() -> None:
                for line in stderr:
                    stderr_lines.append(line)
                    if progress is None or errors:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    try:
                        local_index = int(item.get("batch_index", 0))
                        with mapping_lock:
                            global_index = local_to_global.get(local_index, -1)
                        item["request_index"] = global_index + 1
                        item["request_total"] = len(request_list)
                        item["process_index"] = process_index + 1
                        item["process_total"] = processes
                        with callback_lock:
                            progress(item)
                    except BaseException as error:
                        errors.append(error)
                        record_worker_failure(error)
                        _terminate_process(process)

            stderr_thread = threading.Thread(
                target=read_progress, name=f"smp-progress-{process_index + 1}"
            )
            stderr_thread.start()
            local_index = 0
            first: tuple[int, Mapping[str, Any]] | None = (process_index, request_list[process_index])
            while not stop.is_set():
                if first is not None:
                    global_index, request = first
                    first = None
                else:
                    try:
                        global_index, request = pending.get_nowait()
                    except queue.Empty:
                        break
                local_index += 1
                with mapping_lock:
                    local_to_global[local_index] = global_index
                process.stdin.write(payload([request]))
                process.stdin.flush()
                line = process.stdout.readline()
                if not line:
                    # EOF need not mean the process has exited. Bound this
                    # status check so a solver closing stdout cannot hang us.
                    try:
                        _check_interrupted(process.wait(timeout=0.1))
                    except subprocess.TimeoutExpired:
                        pass
                    raise RuntimeError(
                        f"Go batch ended before request {global_index + 1}: "
                        f"{''.join(stderr_lines).strip()}"
                    )
                completed.append((global_index, json.loads(line)))
            process.stdin.close()
            returncode = process.wait()
            _check_interrupted(returncode)
            if returncode != 0:
                raise RuntimeError(
                    f"Go batch exited with {returncode}: {''.join(stderr_lines).strip()}"
                )
        except BaseException as error:
            if process is None and isinstance(error, _BatchCancelled):
                # This worker never launched; the origin is already recorded.
                raise
            record_worker_failure(errors[0] if errors else error)
            stop.set()
            if process is not None:
                _terminate_process(process)
            if errors:
                raise errors[0]
            raise
        finally:
            if process is not None:
                if process.stdin is not None and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                # Thread.start can fail before its underlying thread exists.
                # ident is also retained after a successfully started reader exits.
                if stderr_thread is not None and stderr_thread.ident is not None:
                    stderr_thread.join()
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
                with process_lock:
                    active.discard(process)
        if errors:
            stop.set()
            raise errors[0]
        return completed

    pool = ThreadPoolExecutor(max_workers=processes, thread_name_prefix="smp-go")
    futures = []
    try:
        futures = [pool.submit(worker, index) for index in range(processes)]
        remaining = set(futures)
        while remaining:
            completed, remaining = wait(remaining, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in completed:
                # Inspect the stored worker exception as a value. An actual
                # KeyboardInterrupt in this coordinator still reaches the outer
                # cleanup and bare raise, rather than becoming a worker error.
                error = future.exception()
                if error is not None:
                    origin = first_worker_failure()
                    raise origin if origin is not None else error
                for index, response in future.result():
                    ordered[index] = response
    except BaseException:
        # Cancel native children before executor shutdown waits for workers
        # blocked in readline(). Registration and launch share the same lock.
        cancel_active()
        for future in futures:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    responses = [item for item in ordered if item is not None]
    if len(responses) != len(request_list):
        raise RuntimeError("parallel result assembly lost responses")
    return check_responses(responses, check)


def print_progress(event: Mapping[str, Any]) -> None:
    """Render progress events from either Go command."""

    request = event.get("request_id", "<unknown>")
    location = f"[{event.get('request_index', '?')}/{event.get('request_total', '?')}"
    if int(event.get("process_total", 1)) > 1:
        location += f" p{event['process_index']}"
    location += "]"
    kind = str(event.get("event", "progress"))
    if kind == "path_heartbeat":
        detail = (
            f"{event.get('stage')} path {event.get('path_index')}/"
            f"{event.get('total_paths')} step {event.get('step')}"
        )
    elif kind == "path_completed":
        detail = (
            f"{event.get('stage')} {event.get('completed_paths')}/"
            f"{event.get('total_paths')} paths; last={event.get('category')}"
        )
    elif kind == "step_heartbeat":
        detail = f"step {event.get('step')}/{event.get('total_steps')}"
    elif kind.startswith("scenario_"):
        detail = f"scenario {event.get('scenario_index')}/{event.get('scenario_count')}"
    elif kind in {"request_rejected", "request_failed"}:
        detail = f"{kind}: {event.get('message', '<no detail>')}"
    else:
        detail = kind
    print(
        f"{location} {request}: {detail} "
        f"({float(event.get('elapsed_seconds', 0.0)):.1f}s)",
        file=sys.stderr,
        flush=True,
    )

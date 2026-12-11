"""Build and compare real legacy/candidate kinetic implementations.

This gate uses only the standard library. In particular, request generation
does not import either source tree's Python bindings or solver implementation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
from typing import Any
import zlib


ENCODING = "base64+zlib+f64le"
IGNORED_DIRECTORIES = {".git", "bin", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
ENVIRONMENT_KEYS = (
    "CGO_ENABLED", "CGO_CFLAGS", "CGO_CPPFLAGS", "CGO_LDFLAGS", "CC", "CXX",
    "GOFLAGS", "GOTOOLCHAIN", "GOAMD64", "GOMAXPROCS", "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MOMENT_TRANSPORT_WORKERS",
    "MOMENT_COMPRESSION_WORKERS",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def encode_array(values: list[float], *shape: int) -> dict[str, str]:
    if math.prod(shape) != len(values) or not shape or any(n < 0 for n in shape):
        raise ValueError("array shape does not match values")
    raw = struct.pack(f"<{len(values)}d", *values)
    return {"encoding": ENCODING, "shape": "x".join(map(str, shape)),
            "data": base64.b64encode(zlib.compress(raw, 9)).decode("ascii")}


def decode_array(value: dict[str, Any]) -> tuple[tuple[int, ...], bytes]:
    if value.get("encoding") != ENCODING or set(value) != {"encoding", "shape", "data"}:
        raise ValueError("invalid encoded array fields")
    parts = value["shape"].split("x")
    if not parts or any(not re.fullmatch(r"0|[1-9][0-9]*", part) for part in parts):
        raise ValueError("invalid encoded array shape")
    shape = tuple(map(int, parts))
    raw = zlib.decompress(base64.b64decode(value["data"], validate=True))
    if len(raw) != 8 * math.prod(shape):
        raise ValueError("encoded array byte count disagrees with shape")
    return shape, raw


def parse_json(data: bytes | str) -> Any:
    # Go marshals negative scalar zero as -0. Ordinary json.loads would parse
    # that token as integer zero, silently destroying the bit comparison.
    def integer(token: str) -> int | float:
        return -0.0 if token == "-0" else int(token)

    def nonfinite(token: str) -> Any:
        raise ValueError(f"nonfinite JSON scalar {token}")

    return json.loads(data, parse_int=integer, parse_constant=nonfinite)


def read_jsonl(path: Path) -> list[Any]:
    return [parse_json(line) for line in path.read_bytes().splitlines() if line.strip()]


class ExactComparison:
    """Compare wire structures, preserving scientific bits and field presence."""

    def __init__(self, limit: int = 100) -> None:
        self.errors: list[str] = []
        self.limit = limit
        self.finite_scalars = 0
        self.encoded_elements = 0
        self.permitted_nan_elements = 0

    def fail(self, path: str, message: str) -> None:
        if len(self.errors) < self.limit:
            self.errors.append(f"{path}: {message}")

    @staticmethod
    def ignored(key: str, parent: dict[str, Any], path: str) -> bool:
        return key == "elapsed_seconds" and (path.endswith(".diagnostics") or isinstance(parent.get("event"), str))

    def compare(self, expected: Any, actual: Any, path: str = "$") -> None:
        if len(self.errors) >= self.limit:
            return
        if isinstance(expected, dict) and isinstance(actual, dict):
            left = {key for key in expected if not self.ignored(key, expected, path)}
            right = {key for key in actual if not self.ignored(key, actual, path)}
            if left != right:
                self.fail(path, f"field sets differ: missing={sorted(left-right)}, added={sorted(right-left)}")
            if expected.get("encoding") == ENCODING or actual.get("encoding") == ENCODING:
                self.compare_array(expected, actual, path)
                return
            for key in sorted(left & right):
                self.compare(expected[key], actual[key], f"{path}.{key}")
            return
        if isinstance(expected, list) and isinstance(actual, list):
            if len(expected) != len(actual):
                self.fail(path, f"length {len(actual)} != {len(expected)}")
            for index, (left, right) in enumerate(zip(expected, actual)):
                self.compare(left, right, f"{path}[{index}]")
            return
        if isinstance(expected, bool) or isinstance(actual, bool):
            if type(expected) is not type(actual) or expected != actual:
                self.fail(path, f"boolean/type differs: {expected!r} != {actual!r}")
            return
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if isinstance(expected, int) and isinstance(actual, int):
                if expected != actual:
                    self.fail(path, f"integer {actual} != {expected}")
                return
            if not math.isfinite(expected) or not math.isfinite(actual):
                self.fail(path, "nonfinite scientific scalar")
                return
            self.finite_scalars += 1
            left, right = struct.pack("<d", expected), struct.pack("<d", actual)
            if left != right:
                self.fail(path, f"binary64 {right.hex()} != {left.hex()} ({actual!r} != {expected!r})")
            return
        if type(expected) is not type(actual) or expected != actual:
            self.fail(path, f"value/type differs: {expected!r} != {actual!r}")

    def compare_array(self, expected: dict[str, Any], actual: dict[str, Any], path: str) -> None:
        try:
            left_shape, left = decode_array(expected)
            right_shape, right = decode_array(actual)
        except (ValueError, TypeError, KeyError, zlib.error) as error:
            self.fail(path, f"array decode failed: {error}")
            return
        if left_shape != right_shape:
            self.fail(path, f"shape {right_shape} != {left_shape}")
        allow_nan = path.rsplit(".", 1)[-1] in {
            "edge_potential", "final_edge_potential", "native_edge_potential", "final_native_edge_potential",
        }
        for index in range(min(len(left), len(right)) // 8):
            a, b = left[8*index:8*index+8], right[8*index:8*index+8]
            x, y = struct.unpack("<d", a)[0], struct.unpack("<d", b)[0]
            self.encoded_elements += 1
            if not math.isfinite(x) or not math.isfinite(y):
                if allow_nan and math.isnan(x) and math.isnan(y):
                    self.permitted_nan_elements += 1
                else:
                    self.fail(f"{path}[{index}]", "unexpected nonfinite array element")
            if a != b:
                self.fail(f"{path}[{index}]", f"binary64 {b.hex()} != {a.hex()}")

    def result(self) -> dict[str, Any]:
        return {"passed": not self.errors, "errors": self.errors, "finite_scalars": self.finite_scalars,
                "encoded_elements": self.encoded_elements, "permitted_nan_elements": self.permitted_nan_elements}



def source_fingerprint(root: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or any(part in IGNORED_DIRECTORIES or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix not in {".go", ".mod", ".sum", ".py"}:
            continue
        data = path.read_bytes()
        files[relative.as_posix()] = {"bytes": len(data), "sha256": sha256(data)}
    fingerprint: dict[str, Any] = {"root": str(root), "files": files, "sha256": sha256(json_bytes(files))}
    if (root / ".git").exists():
        for name, arguments in (("commit", ["rev-parse", "HEAD"]), ("status", ["status", "--porcelain=v1"])):
            result = subprocess.run(["git", *arguments], cwd=root, capture_output=True, check=True)
            fingerprint[name] = result.stdout.decode("utf-8").strip()
    return fingerprint


def execute(command: list[str], cwd: Path, environment: dict[str, str], prefix: Path,
            *, stdin: bytes | None = None, timeout: int = 600) -> dict[str, Any]:
    result = subprocess.run(command, cwd=cwd, env=environment, input=stdin, capture_output=True, timeout=timeout)
    prefix.with_suffix(".stdout").write_bytes(result.stdout)
    prefix.with_suffix(".stderr").write_bytes(result.stderr)
    record = {"command": command, "cwd": str(cwd), "returncode": result.returncode,
              "stdout": prefix.with_suffix(".stdout").name, "stderr": prefix.with_suffix(".stderr").name}
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {command!r}\n{result.stderr.decode('utf-8', errors='replace')[-4000:]}")
    return record


def build_and_run(label: str, root: Path, output: Path, environment: dict[str, str], backend: str,
                  requests: bytes, probes: bytes, probe_source: bytes, timeout: int) -> dict[str, Any]:
    directory = output / label
    directory.mkdir()
    source = source_fingerprint(root)
    (directory / "source-before.json").write_bytes(json_bytes(source))
    suffix = ".exe" if os.name == "nt" else ""
    binary, probe_binary = directory / f"smp-kinetic{suffix}", directory / f"kinetic-probe{suffix}"
    tags = "" if backend == "purego" else backend
    records = [execute(["go", "build", "-trimpath", "-mod=readonly", "-tags", tags, "-o", str(binary), "./cmd/smp-kinetic"],
                       root, environment, directory / "build-cli", timeout=timeout)]
    probe_root = directory / "probe-module"
    probe_root.mkdir()
    (probe_root / "main.go").write_bytes(probe_source)
    version = re.search(r"(?m)^go\s+(\S+)", (root / "go.mod").read_text(encoding="utf-8"))
    if version is None:
        raise ValueError("source go.mod has no Go version")
    (probe_root / "go.mod").write_text(
        f"module kinetic-legacy-probe\n\ngo {version[1]}\n\nrequire smp-meso v0.0.0\n\nreplace smp-meso => {json.dumps(root.as_posix())}\n",
        encoding="utf-8")
    records.append(execute(["go", "build", "-trimpath", "-mod=mod", "-tags", tags, "-o", str(probe_binary), "."],
                           probe_root, environment, directory / "build-probe", timeout=timeout))
    records.append(execute([str(binary), "batch"], root, environment, directory / "cli", stdin=requests, timeout=timeout))
    records.append(execute([str(binary), "batch", "--progress", "jsonl", "--progress-step-interval", "1"],
                           root, environment, directory / "cli-progress", stdin=requests, timeout=timeout))
    records.append(execute([str(probe_binary)], probe_root, environment, directory / "probe", stdin=probes, timeout=timeout))
    after = source_fingerprint(root)
    (directory / "source-after.json").write_bytes(json_bytes(after))
    if after["sha256"] != source["sha256"]:
        raise RuntimeError(f"{label} source changed during validation")
    return {"source": source, "backend": backend, "commands": records,
            "binary_sha256": sha256(binary.read_bytes()), "probe_binary_sha256": sha256(probe_binary.read_bytes())}


def compare_outputs(output: Path, expected_count: int) -> dict[str, Any]:
    comparison = ExactComparison()
    for name in ("cli.stdout", "cli-progress.stdout", "cli-progress.stderr", "probe.stdout"):
        baseline, candidate = read_jsonl(output / "baseline" / name), read_jsonl(output / "candidate" / name)
        comparison.compare(baseline, candidate, f"$.{name}")
    for label in ("baseline", "candidate"):
        plain = read_jsonl(output / label / "cli.stdout")
        progress = read_jsonl(output / label / "cli-progress.stdout")
        probes = read_jsonl(output / label / "probe.stdout")
        for name, values in (("cli", plain), ("cli-progress", progress), ("probe", probes)):
            if len(values) != expected_count:
                comparison.fail(f"$.{label}.{name}", f"case count {len(values)} != {expected_count}")
        comparison.compare(plain, progress, f"$.{label}.progress-invariance")
        for index, (wire, probe) in enumerate(zip(plain, probes)):
            if "error" in wire:
                comparison.fail(f"$.{label}.cli[{index}]", f"valid case rejected: {wire['error']}")
                continue
            comparison.compare(wire["result"], probe["run"], f"$.{label}.cli-api[{index}]")
            comparison.compare(probe["trace_whole"], probe["trace_continued"], f"$.{label}.continuation[{index}]")
    return comparison.result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True, help="external JSONL public API probe inputs")
    parser.add_argument("--probe-source", type=Path, required=True, help="external common public API Go probe")
    parser.add_argument("--backend", choices=("purego", "openblas", "accelerate"), default="purego")
    parser.add_argument("--baseline-only", action="store_true", help="freeze baseline artifacts before candidate integration")
    parser.add_argument("--reuse-baseline", action="store_true", help="compare using this output directory's frozen baseline")
    parser.add_argument("--timeout", type=int, default=600, help="per-command timeout in seconds")
    args = parser.parse_args(argv)
    if not args.baseline_only and args.candidate_root is None:
        parser.error("--candidate-root is required unless --baseline-only is selected")
    if args.baseline_only and args.reuse_baseline:
        parser.error("--baseline-only and --reuse-baseline are mutually exclusive")
    if args.backend == "accelerate" and sys.platform != "darwin":
        parser.error("accelerate requires macOS")
    output = args.output.resolve()
    baseline_root = args.baseline_root.resolve()
    case_input = args.cases.resolve().read_bytes()
    cases = [parse_json(line) for line in case_input.splitlines() if line.strip()]
    if not cases:
        raise ValueError("external case input is empty")
    identifiers = [case["request"]["request_id"] for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("external case request IDs must be unique")
    requests = b"".join(json_bytes(case["request"]) for case in cases)
    probes = b"".join(json_bytes(case) for case in cases)
    probe_source = args.probe_source.resolve().read_bytes()
    environment = dict(os.environ)
    environment["GOWORK"] = "off"
    if args.backend == "purego":
        environment["CGO_ENABLED"] = "0"
    environment_snapshot = {key: environment.get(key) for key in ENVIRONMENT_KEYS}
    if args.reuse_baseline:
        manifest = parse_json((output / "manifest.json").read_bytes())
        for key, expected in (("case_input_sha256", sha256(case_input)), ("requests_sha256", sha256(requests)), ("probes_sha256", sha256(probes)),
                              ("probe_source_sha256", sha256(probe_source)), ("backend", args.backend),
                              ("environment", environment_snapshot)):
            if manifest.get(key) != expected:
                raise ValueError(f"frozen baseline {key} differs from this invocation")
        if manifest["baseline"]["source"]["sha256"] != source_fingerprint(baseline_root)["sha256"]:
            raise ValueError("baseline source no longer matches its frozen manifest")
        if (output / "candidate").exists():
            raise ValueError("candidate output already exists; choose a fresh output directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("output directory must be new or empty")
        output.mkdir(parents=True, exist_ok=True)
        (output / "cases-input.jsonl").write_bytes(case_input)
        (output / "requests.jsonl").write_bytes(requests)
        (output / "probe-cases.jsonl").write_bytes(probes)
        (output / "probe-main.go").write_bytes(probe_source)
        go_environment = subprocess.run(["go", "env", "-json"], env=environment, capture_output=True, check=True).stdout
        (output / "go-env.json").write_bytes(go_environment)
        manifest = {"schema": 1, "backend": args.backend, "case_count": len(cases),
                    "cases_source": str(args.cases.resolve()), "probe_source": str(args.probe_source.resolve()),
                    "case_input_sha256": sha256(case_input),
                    "requests_sha256": sha256(requests), "probes_sha256": sha256(probes),
                    "probe_source_sha256": sha256(probe_source), "go_env_sha256": sha256(go_environment),
                    "environment": environment_snapshot, "host": {"platform": platform.platform(), "python": sys.version},
                    "contract": "binary64 exact; array shape/bytes, fields/null, decisions exact; only diagnostics/progress elapsed_seconds excluded"}
        manifest["baseline"] = build_and_run("baseline", baseline_root, output, environment, args.backend,
                                             requests, probes, probe_source, args.timeout)
        # Keep the completed independent baseline auditable even when a later
        # candidate build/run fails or its source changes during the gate.
        (output / "manifest.json").write_bytes(json_bytes(manifest))
    if not args.baseline_only:
        manifest["candidate"] = build_and_run("candidate", args.candidate_root.resolve(), output, environment, args.backend,
                                              requests, probes, probe_source, args.timeout)
        report = compare_outputs(output, len(cases))
        (output / "comparison.json").write_bytes(json_bytes(report))
        manifest["comparison"] = report
    else:
        report = {"passed": None, "status": "baseline frozen; candidate comparison pending"}
    (output / "manifest.json").write_bytes(json_bytes(manifest))
    print(json.dumps({"output": str(output), "case_count": len(cases), **report}, indent=2))
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Require a complete, executed local parity suite for one explicit backend."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

QWEN = "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"


def suite(backend):
    if backend == "metal-tensor":
        return "qwen_paged_tensor_fp32", {
            f"qwen_paged_tensor_{mode}" for mode in ("fp32", "fp16", "bf16")
        } | {"qwen_paged_wide_gate_fp16", "qwen_paged_wide_gate_bf16"}
    if backend == "metal":
        return "qwen_metal", {
            "qwen_metal",
            "qwen_metal_pool",
            "qwen_metal_pool_bf16_kv",
        }
    kind = "host" if backend == "host-check" else "device"
    main = f"qwen_discrete_{kind}"
    return main, {
        main,
        main + "_cli",
        main + "_serving",
        f"discrete_{kind}_formats",
        f"discrete_{kind}_pool",
    }


def verify(backend, xml):
    main, required = suite(backend)
    cases = xml.findall("testcase")
    if len(cases) != len(required) or {c.get("name") for c in cases} != required:
        raise ValueError("missing or duplicate backend tests")
    for case in cases:
        if case.get("status") != "run" or any(
            case.find(t) is not None for t in ("skipped", "failure", "error")
        ):
            raise ValueError(f"incomplete test {case.get('name')}")
    if backend == "metal-tensor":
        evidence = []
        for case in cases:
            mode = case.get("name").split("_")[-1]
            rows = (case.findtext("system-out") or "").splitlines()
            expected = []
            for kv in ("fp32", "int4"):
                counts = "120 24 24 0 0 0" if kv == "fp32" else "0 0 0 24 0 0"
                if mode == "fp32":
                    counts = "0 0 0 0 0 24"
                wide = case.get("name").startswith("qwen_paged_wide_gate_")
                executed = 24 if wide and kv == "fp32" else 0
                expected.extend(
                    f"{mode} {kv} {pages} {counts} wide={executed}" for pages in (4, 8)
                )
            if rows != expected:
                raise ValueError(f"missing or incorrect {mode} kernel dispatches")
            evidence.extend(rows)
        return evidence
    lines = (
        next(c for c in cases if c.get("name") == main).findtext("system-out") or ""
    ).splitlines()
    # Match the fixed original-Qwen comparisons in tests/metal.cpp and
    # tests/discrete.cpp. A passing process alone cannot prove coverage.
    metal = backend == "metal"
    if len(lines) != (31 if metal else 5) or not lines[0].strip():
        raise ValueError("incomplete parity output")
    if not metal and lines[0] != backend:
        raise ValueError("wrong discrete backend")
    number = r"([0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    pattern = (
        rf"CPU vs Metal RMSE {number} top ([0-9]+) vs ([0-9]+)"
        if metal
        else rf"logits 151936 max {number} rms {number} argmax ([0-9]+) ([0-9]+)"
    )
    for line in lines[1:]:
        match = re.fullmatch(pattern, line)
        if not match:
            raise ValueError("invalid parity output")
        *errors, ref, got = match.groups()
        if int(ref) != int(got) or int(ref) >= 151936:
            raise ValueError("invalid parity top token")
        rms = float(errors[-1])
        if metal:
            if not rms < 0.005:
                raise ValueError("Metal RMSE outside tolerance")
        elif not (rms < 0.002 and rms <= float(errors[0]) < 0.01):
            raise ValueError("discrete errors outside tolerance")
    return lines


def _model_argument(backend, name, command):
    """Match the actual argument layouts in CMakeLists.txt, including optional HTTP."""
    main, _ = suite(backend)
    if backend == "metal-tensor":
        mode = name.rsplit("_", 1)[1]
        enabled = "0" if mode == "fp32" else "1"
        flags = ["SLIE_METAL_TENSOR_GATE_128=1"] if name.startswith("qwen_paged_wide_gate_") else []
        if (
            len(command) == 11 + len(flags)
            and command[8:-3] == flags
            and command[1:3] == ["-E", "env"]
            and command[4:8]
            == [
                f"SLIE_METAL_COMPUTE={mode}",
                f"SLIE_METAL_FLASH={enabled}",
                f"SLIE_METAL_TENSOR={enabled}",
                f"SLIE_METAL_MATMUL={enabled}",
            ]
            and Path(command[-2]).name == "metal_paged_tensor.py"
        ):
            return command[-1]
    elif backend == "metal" or name == main:
        tail = ["bf16"] if name == "qwen_metal_pool_bf16_kv" else []
        if len(command) == 2 + len(tail) and command[2:] == tail:
            return command[1]
    elif name == main + "_cli":
        if (
            len(command) == 7
            and Path(command[1]).name == "discrete_cli.py"
            and command[6] == backend
        ):
            return command[5]
    elif name == main + "_serving":
        if (
            len(command) in (10, 11)
            and command[1:3] == ["-E", "env"]
            and Path(command[5]).name == "discrete_serving.py"
            and command[9] == backend
            and command[10:] in ([], ["--http"])
        ):
            return command[8]
    elif len(command) == 3 and Path(command[1]).name == "discrete_formats.py":
        # Format and pool fixtures construct synthetic models locally.
        return None
    raise ValueError(f"unexpected backend command for {name}")


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _artifact_paths(build, backend, name, command):
    """Bind each native role to the target in this single-config build."""
    main, _ = suite(backend)
    host = backend == "host-check"
    checker = "check_discrete_host" if host else "check_discrete"
    if backend == "metal":
        roles = {0: "check_metal" if name == main else "check_metal_pool"}
    elif backend == "metal-tensor" or name.endswith("_serving"):
        library = "discrete_test_engine" if host else "slie_engine"
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        roles = {3: f"lib{library}{suffix}"}
        if name.endswith("_serving"):
            roles.update({6: "slie", 7: "slie-fit"})
    elif name == main:
        roles = {0: checker}
    elif name.endswith("_cli"):
        roles = {2: "slie", 3: "check_discrete_cli" if host else "slie", 4: "slie-fit"}
    elif name.endswith("_formats"):
        roles = {2: checker}
    else:
        roles = {2: "check_discrete_pool_host" if host else "check_discrete_pool_device"}
    for index, target in roles.items():
        arg = command[index]
        if arg.startswith("SLIE_LIBRARY="):
            if index != 3 or not target.startswith("lib"):
                raise ValueError("unexpected library assignment")
            arg = arg.removeprefix("SLIE_LIBRARY=")
        elif target.startswith("lib"):
            raise ValueError("missing SLIE_LIBRARY assignment")
        path = Path(arg)
        if (not path.is_absolute() or path.name != target
                or path.parent.resolve() != build.resolve() or path.is_symlink()
                or not path.is_file()):
            raise ValueError(f"wrong or missing target {target} for {name}")
    # Include launcher, interpreter and test script as well as SLIE targets.
    indexes = set(roles) | {0}
    if backend == "metal-tensor":
        indexes.update((-3, -2))
    elif name.endswith("_serving"):
        indexes.update((4, 5))
    elif backend != "metal" and name != main:
        indexes.add(1)
    for index in sorted(indexes):
        path = Path(command[index].removeprefix("SLIE_LIBRARY="))
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"missing test artifact for {name}")
        yield path.resolve(strict=True)


def _fingerprint(path):
    with path.open("rb") as stream:
        stamp = _stamp(os.fstat(stream.fileno()))
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stamp(os.fstat(stream.fileno())) != stamp or _stamp(path.stat()) != stamp:
            raise ValueError(f"changing test artifact {path.name}")
        return digest, stamp


def _metal_bindings(root, backend, mode):
    expected = f"SLIE Metal weights {mode} bytes=485452288"
    counts = {}
    for case in root.findall("testcase"):
        output = case.find("system-out")
        rows = (case.findtext("system-out") or "").splitlines()
        markers = [row for row in rows if row.startswith("SLIE Metal weights")]
        if markers != [expected] * (2 if backend == "metal-tensor" else 1):
            raise ValueError(f"incorrect weight binding for {case.get('name')}")
        counts[case.get("name")] = len(markers)
        output.text = "\n".join(row for row in rows if row != expected)
    return {"mode": mode, "loads": counts}


def _binding(cmd, backend, build):
    _, required = suite(backend)
    tests = json.loads(subprocess.check_output([*cmd, "--show-only=json-v1"]))["tests"]
    if (
        len(tests) != len(required)
        or {t["name"] for t in tests} != required
        or any(not t.get("command") for t in tests)
    ):
        raise ValueError(
            "build all backend targets with testing, text, serving dependencies and Qwen"
        )
    commands = {t["name"]: t["command"] for t in tests}
    models = {}
    artifacts = {}
    for name, command in commands.items():
        arg = _model_argument(backend, name, command)
        for artifact in _artifact_paths(build, backend, name, command):
            if str(artifact) not in artifacts:
                artifacts[str(artifact)] = _fingerprint(artifact)
        if arg is not None:
            path = Path(arg)
            if not path.is_absolute():
                raise ValueError(f"ambiguous checkpoint path for {name}")
            models[name] = path.resolve(strict=True)
    if not models or len(set(models.values())) != 1:
        raise ValueError("backend tests disagree on checkpoint")
    model = next(iter(models.values()))
    with model.open("rb") as stream:
        stamp = _stamp(os.fstat(stream.fileno()))
        if (
            hashlib.file_digest(stream, "sha256").hexdigest() != QWEN
            or _stamp(os.fstat(stream.fileno())) != stamp
            or _stamp(model.stat()) != stamp
        ):
            raise ValueError("unexpected or changing Qwen checkpoint")
    return commands, models, stamp, artifacts


def run(build, backend):
    if os.getenv("PYTHONOPTIMIZE"):
        raise ValueError("Python assertions must be enabled for backend tests")
    _, required = suite(backend)
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    device = "metal" if backend == "metal-tensor" else backend
    if backend == "metal-tensor" and "SLIE_TEST_METAL_TENSOR:BOOL=ON" not in cache:
        raise ValueError("Metal tensor tests disabled in this build")
    if backend != "host-check" and f"SLIE_{device.upper()}:BOOL=ON" not in cache:
        raise ValueError(f"{backend} disabled in this build")
    cmd = [
        "ctest",
        "--test-dir",
        str(build),
        "-R",
        "^(" + "|".join(sorted(required)) + ")$",
        "--no-tests=error",
    ]
    env = os.environ.copy()
    binding = {}
    if backend == "metal-tensor":
        env.pop("SLIE_METAL_TENSOR_GATE_128", None)
    if device == "metal":
        setting = env.get("SLIE_METAL_MAPPED_WEIGHTS", "0")
        if setting not in ("0", "1"):
            raise ValueError("invalid Metal weight mode")
        env["SLIE_METAL_MAPPED_WEIGHTS"] = setting
        env["SLIE_METAL_BINDING_TRACE"] = "1"
    before = _binding(cmd, backend, build)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "result.xml"
        subprocess.run(
            [
                *cmd,
                "--test-output-size-passed",
                "65536",
                "--output-on-failure",
                "--output-junit",
                report,
            ],
            check=True,
            env=env,
        )
        root = ET.parse(report).getroot()
        if device == "metal":
            mode = "mapped" if setting == "1" else "copied"
            binding["weights"] = _metal_bindings(root, backend, mode)
        lines = verify(backend, root)
    if _binding(cmd, backend, build) != before:
        raise ValueError("backend command, artifact or checkpoint changed during verification")
    print(
        json.dumps(
            {
                "backend": backend,
                "model": QWEN,
                "artifacts_sha256": {k: v[0] for k, v in before[3].items()},
                "commands": before[0],
                **binding,
                "tests": sorted(required),
                "checkpoint_tests": sorted(before[1]),
                ("dispatches" if backend == "metal-tensor" else "parity"): lines,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument(
        "backend", choices=("host-check", "metal", "metal-tensor", "cuda", "hip")
    )
    args = parser.parse_args()
    try:
        run(args.build, args.backend)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))

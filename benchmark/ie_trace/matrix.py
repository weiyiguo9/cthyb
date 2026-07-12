#!/usr/bin/env python3
"""Run an interleaved old/new Release benchmark matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("run.py")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / ".triqs" / "benchmark" / "ie_trace"
PYTHON = Path("/opt/homebrew/bin/python3")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def repetitions(value: str) -> int:
    parsed = positive_int(value)
    if parsed < 5:
        raise argparse.ArgumentTypeError("must be at least 5")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-prefix", type=Path, required=True)
    parser.add_argument("--candidate-prefix", type=Path, required=True)
    parser.add_argument("--triqs-prefix", type=Path, help="optional shared TRIQS dependency prefix")
    parser.add_argument("--baseline-module", default="triqs_cthyb")
    parser.add_argument("--candidate-module", default="triqs_cthyb_ie")
    parser.add_argument("--baseline-label", default="single-key")
    parser.add_argument("--candidate-label", default="batch")
    parser.add_argument("--repetitions", type=repetitions, default=5)
    parser.add_argument("--seed", type=positive_int, default=34788, help="seed for repetition zero")
    parser.add_argument(
        "--models", nargs="+", choices=("offdiag_norm", "kanamori_full"), default=("offdiag_norm", "kanamori_full")
    )
    parser.add_argument("--modes", nargs="+", choices=("tau", "l", "both"), default=("tau", "l", "both"))
    parser.add_argument("--length-cycle", type=positive_int, default=50)
    parser.add_argument("--measurement-moves", type=positive_int, default=5_000_000)
    parser.add_argument("--warmup-moves", type=positive_int, default=1_000_000)
    parser.add_argument("--n-tau", type=positive_int, default=1001)
    parser.add_argument("--n-l", type=positive_int, default=50)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def prepend(environment: dict[str, str], name: str, entries: list[Path]) -> None:
    values = [str(entry) for entry in entries if entry.exists()]
    if environment.get(name):
        values.append(environment[name])
    if values:
        environment[name] = os.pathsep.join(values)


def package_environment(prefix: Path, triqs_prefix: Path | None) -> dict[str, str]:
    prefix = prefix.resolve()
    if not prefix.is_dir():
        raise ValueError(f"package prefix is not a directory: {prefix}")
    environment = os.environ.copy()
    dependency_prefixes = [triqs_prefix.resolve()] if triqs_prefix else []
    if dependency_prefixes and not dependency_prefixes[0].is_dir():
        raise ValueError(f"TRIQS dependency prefix is not a directory: {dependency_prefixes[0]}")
    site_packages = sorted(prefix.glob("lib/python*/site-packages"))
    for dependency in dependency_prefixes:
        site_packages.extend(sorted(dependency.glob("lib/python*/site-packages")))
    if not site_packages:
        raise ValueError(f"no lib/python*/site-packages below package prefix: {prefix}")
    prepend(environment, "PYTHONPATH", site_packages)
    prepend(environment, "PATH", [prefix / "bin"])
    prepend(environment, "CMAKE_PREFIX_PATH", [prefix, *dependency_prefixes])
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    return environment


def parse_record(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate.get("schema_version") == 1:
            return candidate
    raise ValueError("run.py produced no benchmark JSON record")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> int:
    args = parse_args()
    if not PYTHON.is_file():
        raise SystemExit(f"required local Python does not exist: {PYTHON}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = (args.output_dir or DEFAULT_OUTPUT_ROOT / stamp).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "results.jsonl"
    packages = (
        (args.baseline_label, args.baseline_module, args.baseline_prefix.resolve()),
        (args.candidate_label, args.candidate_module, args.candidate_prefix.resolve()),
    )
    environments = {label: package_environment(prefix, args.triqs_prefix) for label, _, prefix in packages}
    failures = 0
    scenario_index = 0

    for repetition in range(args.repetitions):
        seed = args.seed + repetition
        for model in args.models:
            for mode in args.modes:
                ordered_packages = packages if (scenario_index + repetition) % 2 == 0 else tuple(reversed(packages))
                scenario_index += 1
                for label, module, prefix in ordered_packages:
                    stem = f"r{repetition:02d}.{label}.{model}.{mode}.seed{seed}"
                    result_path = output_dir / f"{stem}.json"
                    log_path = output_dir / f"{stem}.log"
                    command = [
                        str(PYTHON),
                        str(RUNNER),
                        "--model", model,
                        "--mode", mode,
                        "--seed", str(seed),
                        "--length-cycle", str(args.length_cycle),
                        "--measurement-moves", str(args.measurement_moves),
                        "--warmup-moves", str(args.warmup_moves),
                        "--n-tau", str(args.n_tau),
                        "--n-l", str(args.n_l),
                        "--package-label", label,
                        "--package-module", module,
                        "--package-prefix", str(prefix),
                        "--output", str(result_path),
                        "--log", str(log_path),
                    ]
                    print(f"[{repetition + 1}/{args.repetitions}] {label} {model} {mode} seed={seed}", file=sys.stderr, flush=True)
                    completed = subprocess.run(
                        command, cwd=output_dir, env=environments[label], text=True, capture_output=True, check=False
                    )
                    try:
                        record = parse_record(completed.stdout)
                    except ValueError as error:
                        record = {
                            "schema_version": 1,
                            "success": False,
                            "package": {"label": label, "module": module, "prefix": str(prefix)},
                            "model": model,
                            "mode": mode,
                            "seed": seed,
                            "error": {"type": type(error).__name__, "message": str(error)},
                            "subprocess": {"returncode": completed.returncode, "stderr": completed.stderr[-4000:]},
                        }
                    record["repetition"] = repetition
                    append_jsonl(results_path, record)
                    if completed.returncode != 0 or not record.get("success"):
                        failures += 1
                        print(completed.stderr[-4000:], file=sys.stderr)

    print(results_path)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

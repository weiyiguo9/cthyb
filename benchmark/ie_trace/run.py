#!/usr/bin/env python3
"""Run one reproducible partition-improved-estimator timing sample."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterator
from contextlib import contextmanager


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / ".triqs" / "benchmark" / "ie_trace"
MEASURE_TIMING_RE = re.compile(
    r"Measure\s+(?P<name>F_(?:tau_partition|l_partition|partition) measure):\s+Duration\s*=\s*(?P<seconds>[0-9.eE+-]+)"
)
NUMBER_OF_MEASURES_RE = re.compile(r"\[Rank 0\] Number of measures:\s*(?P<count>\d+)")
SIMULATION_DURATION_RE = re.compile(r"\[Rank 0\] Simulation duration:\s*(?P<seconds>[0-9.eE+-]+) seconds")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("offdiag_norm", "kanamori_full", "full-kanamori"), required=True)
    parser.add_argument("--mode", choices=("tau", "l", "both"), required=True)
    parser.add_argument("--seed", type=positive_int, default=34788)
    parser.add_argument("--cycles", type=positive_int, help="measurement cycles; overrides --measurement-moves")
    parser.add_argument("--warmup-cycles", type=positive_int, help="warmup cycles; overrides --warmup-moves")
    parser.add_argument("--length-cycle", type=positive_int, default=50)
    parser.add_argument("--measurement-moves", type=positive_int, default=5_000_000)
    parser.add_argument("--warmup-moves", type=positive_int, default=1_000_000)
    parser.add_argument("--n-tau", type=positive_int, default=1001)
    parser.add_argument("--n-l", type=positive_int, default=50)
    parser.add_argument("--package-module", default="triqs_cthyb")
    parser.add_argument("--package-label", default="package")
    parser.add_argument("--package-prefix", type=Path)
    parser.add_argument("--output", type=Path, help="result JSON path")
    parser.add_argument("--log", type=Path, help="captured solver log path")
    args = parser.parse_args()
    if args.model == "full-kanamori":
        args.model = "kanamori_full"
    return args


def cycle_budget(args: argparse.Namespace) -> dict[str, int]:
    cycles = args.cycles if args.cycles is not None else math.ceil(args.measurement_moves / args.length_cycle)
    warmup_cycles = (
        args.warmup_cycles if args.warmup_cycles is not None else math.ceil(args.warmup_moves / args.length_cycle)
    )
    requested_measurement_moves = cycles * args.length_cycle if args.cycles is not None else args.measurement_moves
    requested_warmup_moves = warmup_cycles * args.length_cycle if args.warmup_cycles is not None else args.warmup_moves
    return {
        "length_cycle": args.length_cycle,
        "cycles": cycles,
        "warmup_cycles": warmup_cycles,
        "requested_measurement_moves": requested_measurement_moves,
        "actual_measurement_moves": cycles * args.length_cycle,
        "requested_warmup_moves": requested_warmup_moves,
        "actual_warmup_moves": warmup_cycles * args.length_cycle,
    }


def flush_native_streams() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        ctypes.CDLL(None).fflush(None)
    except (AttributeError, OSError):
        pass


@contextmanager
def capture_native_output(path: Path) -> Iterator[None]:
    """Capture Python and C/C++ stdout/stderr emitted by SolverCore.solve."""
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_stdout = os.dup(sys.stdout.fileno())
    saved_stderr = os.dup(sys.stderr.fileno())
    try:
        flush_native_streams()
        with path.open("w", encoding="utf-8") as stream:
            os.dup2(stream.fileno(), sys.stdout.fileno())
            os.dup2(stream.fileno(), sys.stderr.fileno())
            yield
            flush_native_streams()
    finally:
        os.dup2(saved_stdout, sys.stdout.fileno())
        os.dup2(saved_stderr, sys.stderr.fileno())
        os.close(saved_stdout)
        os.close(saved_stderr)


def parse_measure_timings(log_text: str) -> dict[str, float]:
    entries: dict[str, float] = {}
    for match in MEASURE_TIMING_RE.finditer(log_text):
        entries[match.group("name")] = float(match.group("seconds"))
    return entries


def json_number(value: Any) -> float | dict[str, float]:
    numeric = complex(value)
    if numeric.imag == 0.0:
        return float(numeric.real)
    return {"real": float(numeric.real), "imag": float(numeric.imag)}


def gf_is_finite(value: Any) -> bool:
    import numpy as np

    return all(bool(np.all(np.isfinite(block.data))) for _, block in value)


def make_solver(args: argparse.Namespace, package: Any) -> tuple[Any, Any]:
    import numpy as np
    from triqs.gfs import GfImFreq, iOmega_n, inverse
    from triqs.operators.util.hamiltonians import h_int_kanamori
    from triqs.operators.util.op_struct import set_operator_structure

    beta = 10.0
    n_orb = 2
    mu = 1.0
    U = 2.0
    J = 0.2
    spin_names = ("up", "dn")
    off_diag = args.model == "offdiag_norm"
    gf_struct = set_operator_structure(spin_names, n_orb, off_diag)
    h_int = h_int_kanamori(
        spin_names,
        n_orb,
        np.array([[0.0, U - 3.0 * J], [U - 3.0 * J, 0.0]]),
        np.array([[U, U - 2.0 * J], [U - 2.0 * J, U]]),
        J,
        spin_flip=True,
        pair_hopping=True,
        off_diag=off_diag,
    )

    constr_parameters = package.ConstrParametersT(
        beta=beta, gf_struct=gf_struct, n_tau=args.n_tau, n_iw=257, n_l=args.n_l
    )
    solver = package.SolverCore(constr_parameters)
    if off_diag:
        delta_w = GfImFreq(beta=beta, n_points=257, target_shape=[n_orb, n_orb])
        delta_w.zero()
        for epsilon in (-2.3, 2.3):
            v = np.eye(n_orb) + 0.1 * (np.ones((n_orb, n_orb)) - np.eye(n_orb))
            delta_part = delta_w.copy()
            delta_part << inverse(iOmega_n - epsilon)
            delta_part.from_L_G_R(v.T, delta_part, v)
            delta_w += delta_part
    else:
        delta_w = GfImFreq(beta=beta, n_points=257, target_shape=[1, 1])
        delta_w << inverse(iOmega_n - 2.3) + inverse(iOmega_n + 2.3)
    g0_w = delta_w.copy()
    g0_w << inverse(iOmega_n + mu - delta_w)
    if off_diag:
        solver.G0_iw << g0_w
    else:
        for _, block in solver.G0_iw:
            block << g0_w
    return solver, h_int


def default_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    stem = f"{args.package_label}.{args.model}.{args.mode}.seed{args.seed}.{stamp}.{os.getpid()}"
    result_path = args.output or DEFAULT_OUTPUT_ROOT / f"{stem}.json"
    log_path = args.log or result_path.with_suffix(".log")
    return result_path.resolve(), log_path.resolve()


def main() -> int:
    args = parse_args()
    result_path, log_path = default_paths(args)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    budget = cycle_budget(args)
    record: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "success": False,
        "package": {
            "label": args.package_label,
            "module": args.package_module,
            "prefix": str(args.package_prefix.resolve()) if args.package_prefix else None,
        },
        "model": args.model,
        "mode": args.mode,
        "seed": args.seed,
        "budget": budget,
        "measure_F_partition_stride": 1,
        "measure_F_partition_stride_supported": None,
        "mesh": {"n_tau": args.n_tau, "n_l": args.n_l, "n_iw": 257},
        "environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "solver_wall_seconds": None,
        "simulation_duration_seconds": None,
        "number_of_measures": None,
        "measure_duration_seconds": None,
        "measure_duration_entries": {},
        "diagnostics": {},
        "outputs": {},
        "paths": {"result": str(result_path), "solver_log": str(log_path)},
    }

    exit_code = 0
    try:
        import triqs.utility.mpi as mpi

        if mpi.size != 1:
            raise RuntimeError(f"this Release benchmark is serial-only, got mpi.size={mpi.size}")
        package = importlib.import_module(args.package_module)
        solver, h_int = make_solver(args, package)
        solve_parameters: dict[str, Any] = {
            "h_int": h_int,
            "max_time": -1,
            "random_name": "",
            "random_seed": args.seed,
            "length_cycle": budget["length_cycle"],
            "n_warmup_cycles": budget["warmup_cycles"],
            "n_cycles": budget["cycles"],
            "measure_G_tau": False,
            "measure_F_tau_partition": args.mode in ("tau", "both"),
            "measure_F_l_partition": args.mode in ("l", "both"),
            "measure_density_matrix": False,
            "use_norm_as_weight": args.model == "offdiag_norm",
            "move_double": True,
            "verbosity": 3,
        }
        typed_solve_parameters = package.SolveParametersT(**solve_parameters)
        stride_supported = hasattr(typed_solve_parameters, "measure_F_partition_stride")
        record["measure_F_partition_stride_supported"] = stride_supported
        # The pre-stride single-key baseline accumulated on every event, which is
        # exactly stride=1. Newer bindings receive the value explicitly.
        if stride_supported:
            solve_parameters["measure_F_partition_stride"] = 1
            typed_solve_parameters = package.SolveParametersT(**solve_parameters)
        started = time.perf_counter()
        with capture_native_output(log_path):
            solver.solve(typed_solve_parameters)
        record["solver_wall_seconds"] = time.perf_counter() - started
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        timings = parse_measure_timings(log_text)
        record["measure_duration_entries"] = timings
        record["measure_duration_seconds"] = sum(timings.values()) if timings else None
        number_of_measures_match = NUMBER_OF_MEASURES_RE.search(log_text)
        if number_of_measures_match is None:
            raise RuntimeError("could not parse rank-0 Number of measures from verbosity-3 solver log")
        record["number_of_measures"] = int(number_of_measures_match.group("count"))
        if record["number_of_measures"] != budget["cycles"]:
            raise RuntimeError(
                f"measurement budget mismatch: requested {budget['cycles']} cycles, "
                f"solver reported {record['number_of_measures']}"
            )
        simulation_duration_match = SIMULATION_DURATION_RE.search(log_text)
        if simulation_duration_match:
            record["simulation_duration_seconds"] = float(simulation_duration_match.group("seconds"))
        record["diagnostics"] = {
            "solve_status": int(solver.solve_status),
            "average_order": float(solver.average_order),
            "average_sign_partition": json_number(solver.average_sign_partition),
        }
        for output_name, enabled in (
            ("F_tau_partition", args.mode in ("tau", "both")),
            ("F_l_partition", args.mode in ("l", "both")),
        ):
            value = getattr(solver, output_name)
            present = value is not None
            finite = gf_is_finite(value) if present else False
            record["outputs"][output_name] = {"requested": enabled, "present": present, "finite": finite}
            if enabled and not (present and finite):
                raise RuntimeError(f"requested output {output_name} is missing or non-finite")
            if not enabled and present:
                raise RuntimeError(f"unrequested output {output_name} is unexpectedly present")
        record["package"]["version"] = getattr(package, "__version__", None)
        record["success"] = True
    except Exception as error:  # The failed record is still useful to a matrix run.
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        exit_code = 1

    result_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, sort_keys=True, separators=(",", ":")))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Summarize ie_trace JSON records and evaluate Release performance gates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Any, Iterable


MetricStats = dict[str, int | float]
GroupKey = tuple[str, str, str]
SampleKey = tuple[str, str, str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="JSON, JSONL, or directories containing them")
    parser.add_argument("--single-key-label", default="single-key")
    parser.add_argument("--batch-label", default="batch")
    parser.add_argument("--fused-label", default="fused")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-failed-gates", action="store_true")
    return parser.parse_args()


def input_files(inputs: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for item in inputs:
        if item.is_dir():
            files.update(item.glob("*.jsonl"))
            if not any(item.glob("*.jsonl")):
                files.update(item.glob("*.json"))
        elif item.is_file():
            files.add(item)
        else:
            raise ValueError(f"input does not exist: {item}")
    return sorted(files)


def load_records(inputs: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in input_files(inputs):
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            values = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            value = json.loads(text)
            values = value if isinstance(value, list) else [value]
        records.extend(value for value in values if isinstance(value, dict) and value.get("schema_version") == 1)
    return records


def stats(values: list[float]) -> MetricStats:
    median = statistics.median(values)
    return {
        "n": len(values),
        "median": median,
        "mad": statistics.median(abs(value - median) for value in values),
        "min": min(values),
        "max": max(values),
    }


def summarize_records(records: list[dict[str, Any]]) -> tuple[dict[GroupKey, dict[str, MetricStats]], list[dict[str, Any]]]:
    groups: dict[GroupKey, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    failures: list[dict[str, Any]] = []
    for record in records:
        if not record.get("success"):
            failures.append(record)
            continue
        key = (record["package"]["label"], record["model"], record["mode"])
        for metric in ("measure_duration_seconds", "simulation_duration_seconds", "solver_wall_seconds"):
            value = record.get(metric)
            if isinstance(value, (int, float)):
                groups[key][metric].append(float(value))
    summarized = {key: {metric: stats(values) for metric, values in metrics.items()} for key, metrics in groups.items()}
    return summarized, failures


def sample_metrics(records: list[dict[str, Any]], metric: str) -> dict[SampleKey, float]:
    grouped: dict[SampleKey, list[float]] = defaultdict(list)
    for record in records:
        value = record.get(metric)
        if record.get("success") and isinstance(value, (int, float)):
            key = (record["package"]["label"], record["model"], record["mode"], int(record["seed"]))
            grouped[key].append(float(value))
    return {key: statistics.median(values) for key, values in grouped.items()}


def comparison(name: str, values: list[float], threshold: float, relation: str, context: dict[str, str]) -> dict[str, Any]:
    distribution = stats(values) if values else None
    value = float(distribution["median"]) if distribution else None
    passed = len(values) >= 5 and value is not None and (value >= threshold if relation == ">=" else value <= threshold)
    return {
        "name": name,
        "value": value,
        "distribution": distribution,
        "minimum_paired_samples": 5,
        "relation": relation,
        "threshold": threshold,
        "pass": passed,
        **context,
    }


def evaluate_gates(
    records: list[dict[str, Any]], single_key: str, batch: str, fused: str
) -> dict[str, Any]:
    models = ("offdiag_norm", "kanamori_full")
    measure = sample_metrics(records, "measure_duration_seconds")
    wall = sample_metrics(records, "solver_wall_seconds")
    batch_speedups: list[dict[str, Any]] = []
    fusion_speedups: list[dict[str, Any]] = []
    single_regressions: list[dict[str, Any]] = []
    wall_regressions: list[dict[str, Any]] = []

    for model in models:
        for mode in ("tau", "l"):
            seeds = sorted(
                {seed for label, candidate_model, candidate_mode, seed in measure if (label, candidate_model, candidate_mode) == (single_key, model, mode)}
                & {seed for label, candidate_model, candidate_mode, seed in measure if (label, candidate_model, candidate_mode) == (batch, model, mode)}
            )
            speedups = [
                measure[(single_key, model, mode, seed)] / measure[(batch, model, mode, seed)]
                for seed in seeds
                if measure[(batch, model, mode, seed)] > 0.0
            ]
            batch_speedups.append(comparison("batch/single-key", speedups, 2.0, ">=", {"model": model, "mode": mode}))

            regression_seeds = sorted(
                {seed for label, candidate_model, candidate_mode, seed in measure if (label, candidate_model, candidate_mode) == (batch, model, mode)}
                & {seed for label, candidate_model, candidate_mode, seed in measure if (label, candidate_model, candidate_mode) == (fused, model, mode)}
            )
            regressions = [
                measure[(fused, model, mode, seed)] / measure[(batch, model, mode, seed)] - 1.0
                for seed in regression_seeds
                if measure[(batch, model, mode, seed)] > 0.0
            ]
            single_regressions.append(
                comparison("single-output regression", regressions, 0.05, "<=", {"model": model, "mode": mode})
            )

        fusion_seeds = sorted(
            {seed for label, candidate_model, mode, seed in measure if (label, candidate_model, mode) == (batch, model, "tau")}
            & {seed for label, candidate_model, mode, seed in measure if (label, candidate_model, mode) == (batch, model, "l")}
            & {seed for label, candidate_model, mode, seed in measure if (label, candidate_model, mode) == (fused, model, "both")}
        )
        fusion_values = [
            (measure[(batch, model, "tau", seed)] + measure[(batch, model, "l", seed)])
            / measure[(fused, model, "both", seed)]
            for seed in fusion_seeds
            if measure[(fused, model, "both", seed)] > 0.0
        ]
        fusion_speedups.append(comparison("both fusion", fusion_values, 1.5, ">=", {"model": model, "mode": "both"}))

        for mode in ("tau", "l", "both"):
            seeds = sorted(
                {seed for label, candidate_model, candidate_mode, seed in wall if (label, candidate_model, candidate_mode) == (batch, model, mode)}
                & {seed for label, candidate_model, candidate_mode, seed in wall if (label, candidate_model, candidate_mode) == (fused, model, mode)}
            )
            regressions = [
                wall[(fused, model, mode, seed)] / wall[(batch, model, mode, seed)] - 1.0
                for seed in seeds
                if wall[(batch, model, mode, seed)] > 0.0
            ]
            wall_regressions.append(
                comparison("solver wall regression", regressions, 0.05, "<=", {"model": model, "mode": mode})
            )

    categories = {
        "batch_single_key_speedup": batch_speedups,
        "both_fusion_speedup": fusion_speedups,
        "single_output_regression": single_regressions,
        "solver_wall_regression": wall_regressions,
    }
    checks = [check for category in categories.values() for check in category]
    return {"pass": bool(checks) and all(check["pass"] for check in checks), "checks": categories}


def serializable_summary(summary: dict[GroupKey, dict[str, MetricStats]]) -> list[dict[str, Any]]:
    return [
        {"package": label, "model": model, "mode": mode, **metrics}
        for (label, model, mode), metrics in sorted(summary.items())
    ]


def main() -> int:
    args = parse_args()
    records = load_records(args.inputs)
    summary, failures = summarize_records(records)
    gates = evaluate_gates(records, args.single_key_label, args.batch_label, args.fused_label)
    report = {
        "schema_version": 1,
        "records": len(records),
        "failed_records": len(failures),
        "statistics": serializable_summary(summary),
        "gates": gates,
    }
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if args.allow_failed_gates or (not failures and gates["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

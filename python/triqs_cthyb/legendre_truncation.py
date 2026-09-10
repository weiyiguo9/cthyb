#!/usr/bin/env python3
"""Adaptive or manual strict partition-Legendre truncation utilities."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


def validate_components(components: Iterable[str]) -> tuple[str, ...]:
    values = tuple(str(value) for value in components)
    if not values or len(set(values)) != len(values):
        raise ValueError("components must be non-empty and unique")
    if any(not value or value.startswith(("up_", "down_")) for value in values):
        raise ValueError(f"invalid component names: {values}")
    return values


def validate_cutoff_map(
    cutoffs: Mapping[str, int], components: Sequence[str], n_l: int, label: str
) -> dict[str, int]:
    component_tuple = validate_components(components)
    if set(cutoffs) != set(component_tuple):
        raise ValueError(
            f"{label} cutoff components differ: {sorted(cutoffs)} != {sorted(component_tuple)}"
        )
    result = {component: int(cutoffs[component]) for component in component_tuple}
    if any(value <= 0 or value % 2 or value > n_l for value in result.values()):
        raise ValueError(
            f"{label} cutoffs must be positive even counts <= measured n_l={n_l}: {result}"
        )
    return result


def parse_manual_cutoffs(
    specification: str, components: Sequence[str], n_l: int, label: str
) -> dict[str, int]:
    try:
        values = [int(value.strip()) for value in specification.split(",")]
    except ValueError as error:
        raise ValueError(f"{label} cutoffs must be comma-separated integers") from error
    component_tuple = validate_components(components)
    if len(values) != len(component_tuple):
        raise ValueError(f"{label} cutoffs must contain {len(component_tuple)} integers")
    return validate_cutoff_map(dict(zip(component_tuple, values)), component_tuple, n_l, label)


def validate_calibration_settings(
    *,
    n_l: int,
    search_start_l: int,
    noise_tail_start_l: int,
    noise_tail_stop_l: int,
    tolerance: float,
    sustained_below_pairs: int,
    safety_pairs: int,
) -> dict[str, int | float]:
    paired_n_l = n_l - n_l % 2
    indices = (search_start_l, noise_tail_start_l, noise_tail_stop_l)
    if any(value < 0 or value % 2 for value in indices):
        raise ValueError("Legendre search/noise indices must be non-negative and even")
    if not search_start_l < noise_tail_start_l < noise_tail_stop_l <= paired_n_l:
        raise ValueError(
            "require search_start_l < noise_tail_start_l < noise_tail_stop_l "
            f"<= paired measured n_l={paired_n_l}"
        )
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("legendre cutoff tolerance must be finite and positive")
    if sustained_below_pairs <= 0:
        raise ValueError("sustained_below_pairs must be positive")
    if safety_pairs < 0:
        raise ValueError("safety_pairs must be non-negative")
    if (noise_tail_stop_l - noise_tail_start_l) // 2 < 2:
        raise ValueError("noise-tail interval must contain at least two even/odd pairs")
    return {
        "n_l": int(n_l),
        "paired_n_l": int(paired_n_l),
        "search_start_l": int(search_start_l),
        "noise_tail_start_l": int(noise_tail_start_l),
        "noise_tail_stop_l": int(noise_tail_stop_l),
        "tolerance": float(tolerance),
        "sustained_below_pairs": int(sustained_below_pairs),
        "safety_pairs": int(safety_pairs),
    }


def _block_map(block_gf, components: Sequence[str]) -> tuple[dict[str, Any], int]:
    blocks = {name: gf for name, gf in block_gf}
    expected = {
        f"{spin}_{component}"
        for component in validate_components(components)
        for spin in ("up", "down")
    }
    if set(blocks) != expected:
        raise ValueError(f"unexpected Legendre blocks: {sorted(blocks)} != {sorted(expected)}")
    n_values = {int(blocks[name].data.shape[0]) for name in expected}
    if len(n_values) != 1:
        raise ValueError(f"inconsistent Legendre mesh sizes: {sorted(n_values)}")
    for name in expected:
        if not np.all(np.isfinite(blocks[name].data)):
            raise ValueError(f"non-finite raw Legendre coefficients in {name}")
    return blocks, n_values.pop()


def pair_amplitudes(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(coefficients)
    paired_n_l = values.shape[0] - values.shape[0] % 2
    even = values[:paired_n_l:2]
    odd = values[1:paired_n_l:2]
    reduce_axes = tuple(range(1, values.ndim))
    even_norm_sq = np.sum(np.abs(even) ** 2, axis=reduce_axes)
    odd_norm_sq = np.sum(np.abs(odd) ** 2, axis=reduce_axes)
    starts = np.arange(0, paired_n_l, 2, dtype=int)
    return starts, np.sqrt(0.5 * (even_norm_sq + odd_norm_sq))


def _calibrate_channel(
    starts: np.ndarray, amplitudes: np.ndarray, settings: Mapping[str, int | float]
) -> dict[str, object]:
    noise_mask = (starts >= settings["noise_tail_start_l"]) & (
        starts < settings["noise_tail_stop_l"]
    )
    noise_values = amplitudes[noise_mask]
    if noise_values.size < 2:
        raise ValueError("noise-tail interval contains fewer than two coefficient pairs")
    noise_floor = float(np.sqrt(np.mean(noise_values**2)))
    threshold = float(settings["tolerance"] * noise_floor)
    pre_noise = (starts >= settings["search_start_l"]) & (
        starts < settings["noise_tail_start_l"]
    )
    significant = starts[pre_noise & (amplitudes > threshold)]
    candidate_start = (
        int(settings["search_start_l"])
        if significant.size == 0
        else int(significant[-1] + 2)
    )
    base_cutoff = None
    sustained = int(settings["sustained_below_pairs"])
    for index in np.flatnonzero(starts >= candidate_start):
        if index + sustained > len(amplitudes):
            break
        if np.all(amplitudes[index : index + sustained] <= threshold):
            base_cutoff = int(starts[index])
            break
    status = "resolved"
    recommended = None
    if base_cutoff is None:
        status = "no_sustained_below_threshold_run"
    else:
        proposed = base_cutoff + 2 * int(settings["safety_pairs"])
        if proposed > int(settings["paired_n_l"]):
            status = "insufficient_n_l_for_safety_headroom"
        else:
            recommended = int(proposed)
    return {
        "noise_floor": noise_floor,
        "threshold": threshold,
        "last_significant_pair_start_l": int(significant[-1]) if significant.size else None,
        "base_cutoff": base_cutoff,
        "recommended_cutoff": recommended,
        "status": status,
    }


def calibrate_cutoffs(
    raw_legendre,
    components: Sequence[str],
    settings: Mapping[str, int | float],
    *,
    label: str,
) -> dict[str, object]:
    component_tuple = validate_components(components)
    blocks, n_l = _block_map(raw_legendre, component_tuple)
    if n_l != int(settings["n_l"]):
        raise ValueError(f"{label} measured n_l={n_l} differs from configured n_l={settings['n_l']}")
    channel_analysis: dict[str, dict[str, dict[str, object]]] = {}
    selected: dict[str, int] = {}
    for component in component_tuple:
        arrays = {
            "up": np.asarray(blocks[f"up_{component}"].data),
            "down": np.asarray(blocks[f"down_{component}"].data),
        }
        if arrays["up"].shape != arrays["down"].shape:
            raise ValueError(f"up/down coefficient shapes differ for {component}")
        arrays["spin_average"] = 0.5 * (arrays["up"] + arrays["down"])
        results = {}
        for channel, coefficients in arrays.items():
            starts, amplitudes = pair_amplitudes(coefficients)
            result = _calibrate_channel(starts, amplitudes, settings)
            result["pair_starts_l"] = [int(value) for value in starts]
            result["pair_amplitudes"] = [float(value) for value in amplitudes]
            results[channel] = result
        unresolved = {
            channel: result["status"]
            for channel, result in results.items()
            if result["recommended_cutoff"] is None
        }
        if unresolved:
            raise ValueError(f"unresolved adaptive {label} cutoff for {component}: {unresolved}")
        selected[component] = max(int(result["recommended_cutoff"]) for result in results.values())
        channel_analysis[component] = results
    return {
        "label": label,
        "selected_cutoffs": selected,
        "channel_analysis": channel_analysis,
        "component_rule": "max(up, down, spin_average)",
        "pair_amplitude_rule": "sqrt((||X_2k||^2 + ||X_2k+1||^2) / 2)",
        "settings": dict(settings),
    }


def boundary_check(
    raw_legendre,
    components: Sequence[str],
    calibration: Mapping[str, object],
) -> dict[str, object]:
    component_tuple = validate_components(components)
    blocks, _n_l = _block_map(raw_legendre, component_tuple)
    cutoffs = calibration["selected_cutoffs"]
    channel_analysis = calibration["channel_analysis"]
    diagnostics: dict[str, dict[str, dict[str, object]]] = {}
    violated = False
    for component in component_tuple:
        cutoff = int(cutoffs[component])
        arrays = {
            "up": np.asarray(blocks[f"up_{component}"].data),
            "down": np.asarray(blocks[f"down_{component}"].data),
        }
        arrays["spin_average"] = 0.5 * (arrays["up"] + arrays["down"])
        component_result = {}
        for channel, coefficients in arrays.items():
            starts, amplitudes = pair_amplitudes(coefficients)
            boundary_starts = tuple(value for value in (cutoff - 2, cutoff) if 0 <= value <= starts[-1])
            values = {
                str(value): float(amplitudes[np.flatnonzero(starts == value)[0]])
                for value in boundary_starts
            }
            threshold = float(channel_analysis[component][channel]["threshold"])
            channel_violated = any(value > threshold for value in values.values())
            violated = violated or channel_violated
            component_result[channel] = {
                "threshold": threshold,
                "boundary_pair_amplitudes": values,
                "violated": bool(channel_violated),
            }
        diagnostics[component] = component_result
    return {"violated": bool(violated), "channel_checks": diagnostics}


def truncate_then_enforce_discontinuity(
    raw_legendre,
    cutoffs: Mapping[str, int],
    discontinuities: Mapping[str, np.ndarray],
    components: Sequence[str],
):
    component_tuple = validate_components(components)
    _blocks, n_l = _block_map(raw_legendre, component_tuple)
    validated = validate_cutoff_map(cutoffs, component_tuple, n_l, "Legendre")
    result = raw_legendre.copy()
    for name, gf_l in result:
        component = name.split("_", 1)[1]
        cutoff = validated[component]
        gf_l.data[cutoff:] = 0.0
        ell = np.arange(n_l)
        constraint = np.zeros(n_l)
        retained_even = (ell < cutoff) & (ell % 2 == 0)
        constraint[retained_even] = (
            -2.0 * np.sqrt(2.0 * ell[retained_even] + 1.0) / gf_l.mesh.beta
        )
        norm = float(np.dot(constraint, constraint))
        if norm == 0.0:
            raise ValueError(f"empty retained discontinuity space for {name}")
        correction = np.asarray(discontinuities[name]) - np.tensordot(
            constraint, gf_l.data, axes=(0, 0)
        )
        gf_l.data[:] += correction[None, :, :] * (constraint / norm)[:, None, None]
    return result


def strict_legendre_sigma(
    raw_f_l,
    raw_g_l,
    f_tail_moments,
    iw_template,
    f_cutoffs: Mapping[str, int],
    g_cutoffs: Mapping[str, int],
    components: Sequence[str],
):
    f_jumps = {name: f_tail_moments[name][1] for name, _gf in raw_f_l}
    g_jumps = {name: np.eye(gf.target_shape[0]) for name, gf in raw_g_l}
    f_l_cut = truncate_then_enforce_discontinuity(raw_f_l, f_cutoffs, f_jumps, components)
    g_l_cut = truncate_then_enforce_discontinuity(raw_g_l, g_cutoffs, g_jumps, components)
    f_iw_cut = iw_template.copy()
    g_iw_cut = iw_template.copy()
    f_iw_cut.zero()
    g_iw_cut.zero()
    for name, gf_l in f_l_cut:
        if gf_l.target_shape != (1, 1) or g_l_cut[name].target_shape != (1, 1):
            raise ValueError("strict Legendre ratio currently requires scalar 1x1 solver blocks")
        f_iw_cut[name].set_from_legendre(gf_l)
        g_iw_cut[name].set_from_legendre(g_l_cut[name])
    sigma = f_iw_cut.copy()
    for name, gf in sigma:
        numerator = f_iw_cut[name].data[:, 0, 0]
        denominator = g_iw_cut[name].data[:, 0, 0]
        if np.any(denominator == 0.0):
            raise ZeroDivisionError(f"zero transformed truncated G_l in block {name}")
        gf.data[:, 0, 0] = numerator / denominator
        if not np.all(np.isfinite(gf.data)):
            raise ValueError(f"non-finite strict Legendre Sigma in block {name}")
    return sigma, f_l_cut, g_l_cut, f_iw_cut, g_iw_cut

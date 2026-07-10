"""Worm-F self-energy comparison built from existing TRIQS-family baselines.

The model fixtures are small variants of already-working CTHYB tests:
``test/c++/anderson.cpp`` for the single-block Anderson setup and
``test/c++/kanamori.cpp`` plus ``test/python/kanamori_py.py`` for the
multi-block Kanamori density-density setup.  The Dyson, tail-fit, Legendre, and
CRM comparison paths follow ``test/python/solve_generic.py`` and
``python/triqs_cthyb/solve_generic.py``; tail-fit and measured-Legendre usage was
cross-checked against ``test/python/high_freq_tail.py``,
``test/python/single_site_bethe.py``, and ``test/c++/legendre.cpp``.  The fixed
MPI-rank seed style, conservative tolerances, and ctest registration follow the
existing CTHYB Python/C++ regression tests.

Related CTSEG solve_generic and TPRF DLR/Kanamori tests were inspected as
TRIQS-family context, but no closer baseline than the CTHYB fixtures above was
found for this CT-HYB Worm-F self-energy comparison.
"""

import numpy as np

import triqs.utility.mpi as mpi
from triqs.gfs import BlockGf, Gf, MeshImFreq, inverse, iOmega_n
from triqs.operators import n

from triqs_cthyb import CRMParams, LegendreParams, Solver, TailFitParams, solve_generic
from triqs_cthyb.solve_generic import (
    _build_G0_iw,
    _canonicalize_h_loc0,
    _postprocess_crm,
    _postprocess_dyson,
    _postprocess_legendre,
    _postprocess_tail_fit,
    _prepare_delta_tau_imfreq,
)
from triqs_cthyb.solver_core import SolveParametersT


assert hasattr(SolveParametersT, "measure_F_tau_worm")
assert not hasattr(SolveParametersT, "measure_F_tau")
assert hasattr(SolveParametersT, "measure_F_tau_partition")
assert hasattr(SolveParametersT, "measure_F_l_worm")
assert hasattr(SolveParametersT, "measure_F_l_partition")

HEAD_N_FREQ = 10
LOW_WINDOW = slice(0, 5)
MID_WINDOW = slice(5, 10)


def positive_frequency_diffs(sigma_a, sigma_b, n_freq=HEAD_N_FREQ):
    diffs = {}
    for bl, sigma in sigma_a:
        block_diffs = []
        for iw in sigma.mesh:
            if iw.value.imag <= 0:
                continue
            diff = sigma[iw] - sigma_b[bl][iw]
            block_diffs.append(float(np.max(np.abs(diff))))
            if len(block_diffs) == n_freq:
                break
        assert len(block_diffs) == n_freq
        diffs[bl] = np.array(block_diffs)
    return diffs


def summarize_head_windows(label, diffs):
    all_low = []
    all_mid = []

    for bl, vals in diffs.items():
        low = vals[LOW_WINDOW]
        mid = vals[MID_WINDOW]
        all_low.extend(low)
        all_mid.extend(mid)
        mpi.report(
            f"{label} {bl}: "
            f"low max={low.max():.3f} mean={low.mean():.3f} rms={np.sqrt(np.mean(low * low)):.3f}; "
            f"mid max={mid.max():.3f} mean={mid.mean():.3f} rms={np.sqrt(np.mean(mid * mid)):.3f}"
        )

    all_low = np.array(all_low)
    all_mid = np.array(all_mid)
    return {
        "low_max": float(all_low.max()),
        "low_rms": float(np.sqrt(np.mean(all_low * all_low))),
        "mid_max": float(all_mid.max()),
        "mid_rms": float(np.sqrt(np.mean(all_mid * all_mid))),
    }


def assert_metric_bounds(label, metrics, low_max, low_rms, mid_max, mid_rms):
    assert metrics["low_max"] < low_max, (
        f"{label}: low-window max {metrics['low_max']} >= {low_max}"
    )
    assert metrics["low_rms"] < low_rms, (
        f"{label}: low-window RMS {metrics['low_rms']} >= {low_rms}"
    )
    assert metrics["mid_max"] < mid_max, (
        f"{label}: mid-window max {metrics['mid_max']} >= {mid_max}"
    )
    assert metrics["mid_rms"] < mid_rms, (
        f"{label}: mid-window RMS {metrics['mid_rms']} >= {mid_rms}"
    )


def assert_tail_sanity(label, sigma, reference, start, stop, abs_max, diff_max):
    """Keep tail checks to sanity only; detailed tail agreement is not expected."""
    all_abs = []
    all_diff = []

    for bl, gf in sigma:
        block_abs = []
        block_diff = []
        pos_n = 0
        for iw in gf.mesh:
            if iw.value.imag <= 0:
                continue
            if pos_n >= stop:
                break
            if pos_n >= start:
                value = gf[iw]
                diff = value - reference[bl][iw]
                assert np.all(np.isfinite(value)), f"{label} {bl}: non-finite Sigma at n={pos_n}"
                assert np.all(np.isfinite(diff)), f"{label} {bl}: non-finite tail diff at n={pos_n}"
                block_abs.append(float(np.max(np.abs(value))))
                block_diff.append(float(np.max(np.abs(diff))))
            pos_n += 1

        assert len(block_abs) == stop - start
        all_abs.extend(block_abs)
        all_diff.extend(block_diff)
        mpi.report(
            f"{label} {bl}: tail sanity n={start}..{stop - 1}, "
            f"max |Sigma|={max(block_abs):.3f}, max |delta vs dyson_tail|={max(block_diff):.3f}"
        )

    max_abs = max(all_abs)
    max_diff = max(all_diff)
    assert max_abs < abs_max, f"{label}: tail max |Sigma| {max_abs} >= {abs_max}"
    assert max_diff < diff_max, f"{label}: tail max |delta| {max_diff} >= {diff_max}"


def make_anderson_single_block(n_iw):
    beta = 10.0
    U = 2.0
    mu = 1.0
    V = 1.0
    epsilon = 2.3

    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    delta = Gf(mesh=mesh, target_shape=(2, 2))
    delta.zero()
    delta << V * V * (inverse(iOmega_n - epsilon) + inverse(iOmega_n + epsilon))

    Delta_iw = BlockGf(name_list=["tot"], block_list=[delta], make_copies=True)
    h_loc0 = -mu * (n("tot", 0) + n("tot", 1))
    h_int = U * n("tot", 0) * n("tot", 1)
    return Delta_iw, h_loc0, h_int


def kanamori_density_density_h_int(n_orb=2, U=2.0, J=0.2):
    def N(spin, orb):
        return n(f"{spin}_{orb}", 0)

    H = 0
    for orb in range(n_orb):
        H += U * N("up", orb) * N("down", orb)

    for orb1 in range(n_orb):
        for orb2 in range(n_orb):
            if orb1 != orb2:
                H += (U - 2 * J) * N("up", orb1) * N("down", orb2)

    for orb1 in range(n_orb):
        for orb2 in range(n_orb):
            if orb2 < orb1:
                H += (U - 3 * J) * N("up", orb1) * N("up", orb2)
                H += (U - 3 * J) * N("down", orb1) * N("down", orb2)

    return H


def make_kanamori_block_density_density(n_iw):
    beta = 10.0
    mu = 1.0
    V = 1.0
    epsilon = 2.3
    names = ["up_0", "up_1", "down_0", "down_1"]

    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    blocks = []
    for _ in names:
        delta = Gf(mesh=mesh, target_shape=(1, 1))
        delta << V * (inverse(iOmega_n - epsilon) + inverse(iOmega_n + epsilon))
        blocks.append(delta)

    Delta_iw = BlockGf(name_list=names, block_list=blocks, make_copies=True)
    h_loc0 = -mu * sum(n(bl, 0) for bl in names)
    return Delta_iw, h_loc0, kanamori_density_density_h_int()


def run_generic_self_energy_paths(case):
    Delta_iw, h_loc0, h_int = case["factory"](case["n_iw"])
    mpi.report(
        f"{case['label']}: strong head comparison uses positive Matsubara n=0..4 "
        f"and conservative mid window n=5..9 only; tail-fit window "
        f"n={case['tail_window'][0]}..{case['tail_window'][1]}, alternate stability "
        f"window n={case['tail_alt_window'][0]}..{case['tail_alt_window'][1]}; "
        f"tail region n={case['tail_sanity']['start']}..{case['tail_sanity']['stop'] - 1} "
        "is finite/runaway sanity only"
    )

    res = solve_generic(Delta_iw, h_loc0, h_int, postprocess=None, **case["generic_params"])
    S = res.Solver

    gf_struct = [(bl, gf.target_shape[0]) for bl, gf in Delta_iw]
    h_loc0_op, h_loc0_bl = _canonicalize_h_loc0(h_loc0, gf_struct)
    G0_iw = _build_G0_iw(Delta_iw, h_loc0_bl)

    tail = TailFitParams(
        fit_min_n=case["tail_window"][0],
        fit_max_n=case["tail_window"][1],
        fit_max_moment=3,
    )
    tail_alt = TailFitParams(
        fit_min_n=case["tail_alt_window"][0],
        fit_max_n=case["tail_alt_window"][1],
        fit_max_moment=3,
    )

    paths = {
        "dyson_raw": _postprocess_dyson(S, G0_iw)["Sigma_iw"],
        "dyson_tail": _postprocess_tail_fit(S, G0_iw, tail)["Sigma_iw"],
        "dyson_tail_alt": _postprocess_tail_fit(S, G0_iw, tail_alt)["Sigma_iw"],
        "legendre": _postprocess_legendre(S, G0_iw, LegendreParams(n_l=case["n_l"], use_measured=False))["Sigma_iw"],
        "crm": _postprocess_crm(S, G0_iw, CRMParams(w_max=case["crm_w_max"], eps=case["crm_eps"]))["Sigma_iw"],
    }

    worm_solve_params = case["worm_params"].copy()
    n_tau = worm_solve_params.pop("n_tau")
    worm = Solver(
        beta=Delta_iw.mesh.beta,
        gf_struct=gf_struct,
        n_iw=case["n_iw"],
        n_tau=n_tau,
        delta_interface=True,
    )
    _prepare_delta_tau_imfreq(Delta_iw, worm)
    worm.solve(h_loc0=h_loc0_op, h_int=h_int, **worm_solve_params)
    assert worm.Sigma_iw_improved is not None
    assert worm.Sigma_iw_improved_partition is not None
    assert worm.Sigma_iw_improved_worm_l is not None
    assert worm.Sigma_iw_improved_partition_l is not None
    assert worm.G_moments is not None
    assert worm.Sigma_moments is not None
    assert worm.F_tail_moments is not None
    assert worm.F_tail_moments_partition is not None
    assert worm.F_tail_moments_worm_l is not None
    assert worm.F_tail_moments_partition_l is not None
    for bl, f_tail in worm.F_tail_moments.items():
        assert f_tail.shape[0] >= 3
        np.testing.assert_allclose(f_tail[1], worm.Sigma_moments[bl][0], rtol=0, atol=1e-10)
    for bl, f_tail in worm.F_tail_moments_partition.items():
        assert f_tail.shape[0] >= 3
        np.testing.assert_allclose(f_tail[1], worm.Sigma_moments[bl][0], rtol=0, atol=1e-10)
    for bl, f_tail in worm.F_tail_moments_worm_l.items():
        assert f_tail.shape[0] >= 3
        np.testing.assert_allclose(f_tail[1], worm.Sigma_moments[bl][0], rtol=0, atol=1e-10)
    for bl, f_tail in worm.F_tail_moments_partition_l.items():
        assert f_tail.shape[0] >= 3
        np.testing.assert_allclose(f_tail[1], worm.Sigma_moments[bl][0], rtol=0, atol=1e-10)
    paths["worm_F"] = worm.Sigma_iw_improved
    paths["partition_F"] = worm.Sigma_iw_improved_partition
    paths["worm_F_l"] = worm.Sigma_iw_improved_worm_l
    paths["partition_F_l"] = worm.Sigma_iw_improved_partition_l

    return paths


def compare_case(case):
    mpi.report(f"=== Worm-F self-energy comparison: {case['label']} ===")
    paths = run_generic_self_energy_paths(case)
    reference = paths["dyson_tail"]

    comparisons = {
        "tail_window_stability": paths["dyson_tail_alt"],
        "dyson_raw": paths["dyson_raw"],
        "legendre": paths["legendre"],
        "crm": paths["crm"],
        "worm_F": paths["worm_F"],
        "partition_F": paths["partition_F"],
        "worm_F_l": paths["worm_F_l"],
        "partition_F_l": paths["partition_F_l"],
    }

    for name, sigma in comparisons.items():
        label = f"{case['label']} {name} vs dyson_tail"
        metrics = summarize_head_windows(label, positive_frequency_diffs(sigma, reference))
        bounds = case["bounds"][name]
        assert_metric_bounds(label, metrics, **bounds)

    tail_sanity_paths = dict({"dyson_tail": reference}, **comparisons)
    for name, sigma in tail_sanity_paths.items():
        assert_tail_sanity(
            f"{case['label']} {name}",
            sigma,
            reference,
            **case["tail_sanity"],
        )


CASES = [
    {
        "label": "anderson_single_block",
        "factory": make_anderson_single_block,
        "n_iw": 100,
        "n_l": 30,
        "tail_window": (20, 40),
        "tail_alt_window": (30, 55),
        "tail_sanity": dict(start=20, stop=40, abs_max=1e4, diff_max=1e4),
        "crm_w_max": 8.0,
        "crm_eps": 1e-10,
        "generic_params": dict(
            n_tau=1001,
            n_l=30,
            length_cycle=50,
            n_warmup_cycles=3000,
            n_cycles=120000,
            random_seed=901 + mpi.rank,
            random_name="",
            verbosity=0,
            move_double=False,
        ),
        "worm_params": dict(
            n_tau=1001,
            n_cycles=300000,
            n_warmup_cycles=5000,
            length_cycle=50,
            random_seed=681 + mpi.rank,
            random_name="",
            verbosity=0,
            move_double=False,
            measure_F_tau_worm=True,
            measure_F_tau_partition=True,
            measure_F_l_worm=True,
            measure_F_l_partition=True,
            measure_density_matrix=True,
            use_norm_as_weight=True,
            time_invariance=True,
            worm_eta=0.005,
            worm_prob=10.0,
        ),
        "bounds": {
            "tail_window_stability": dict(low_max=1e-10, low_rms=1e-10, mid_max=1e-10, mid_rms=1e-10),
            "dyson_raw": dict(low_max=1e-10, low_rms=1e-10, mid_max=1e-10, mid_rms=1e-10),
            "legendre": dict(low_max=0.01, low_rms=0.01, mid_max=0.25, mid_rms=0.12),
            "crm": dict(low_max=0.01, low_rms=0.01, mid_max=1.1, mid_rms=0.7),
            "worm_F": dict(low_max=1.1, low_rms=0.8, mid_max=1.8, mid_rms=1.1),
            "partition_F": dict(low_max=1.1, low_rms=0.8, mid_max=1.8, mid_rms=1.1),
            "worm_F_l": dict(low_max=1.1, low_rms=0.8, mid_max=1.8, mid_rms=1.1),
            "partition_F_l": dict(low_max=1.1, low_rms=0.8, mid_max=1.8, mid_rms=1.1),
        },
    },
    {
        "label": "kanamori_block_density_density",
        "factory": make_kanamori_block_density_density,
        "n_iw": 80,
        "n_l": 30,
        "tail_window": (20, 35),
        "tail_alt_window": (25, 45),
        "tail_sanity": dict(start=20, stop=35, abs_max=1e4, diff_max=1e4),
        "crm_w_max": 8.0,
        "crm_eps": 1e-10,
        "generic_params": dict(
            n_tau=801,
            n_l=30,
            length_cycle=50,
            n_warmup_cycles=3000,
            n_cycles=100000,
            random_seed=903 + mpi.rank,
            random_name="",
            verbosity=0,
            move_double=False,
        ),
        "worm_params": dict(
            n_tau=801,
            n_cycles=300000,
            n_warmup_cycles=3000,
            length_cycle=50,
            random_seed=801 + mpi.rank,
            random_name="",
            verbosity=0,
            move_double=False,
            measure_F_tau_worm=True,
            measure_F_tau_partition=True,
            measure_F_l_worm=True,
            measure_F_l_partition=True,
            measure_density_matrix=True,
            use_norm_as_weight=True,
            time_invariance=True,
            worm_eta=0.001,
            worm_prob=10.0,
        ),
        # The off-diagonal Kanamori fixture mixes orbitals inside spin blocks and is much
        # noisier for the v1 same-block Worm-F estimator. This block-diagonal density-density
        # variant keeps a multi-block Kanamori interaction while remaining ctest-sized.
        "bounds": {
            "tail_window_stability": dict(low_max=1e-10, low_rms=1e-10, mid_max=1e-10, mid_rms=1e-10),
            "dyson_raw": dict(low_max=1e-10, low_rms=1e-10, mid_max=1e-10, mid_rms=1e-10),
            "legendre": dict(low_max=0.01, low_rms=0.01, mid_max=0.7, mid_rms=0.25),
            "crm": dict(low_max=0.01, low_rms=0.01, mid_max=1.8, mid_rms=0.9),
            "worm_F": dict(low_max=1.7, low_rms=1.4, mid_max=3.0, mid_rms=1.7),
            "partition_F": dict(low_max=1.7, low_rms=1.4, mid_max=3.0, mid_rms=1.7),
            "worm_F_l": dict(low_max=1.7, low_rms=1.4, mid_max=3.0, mid_rms=1.7),
            "partition_F_l": dict(low_max=1.7, low_rms=1.4, mid_max=3.0, mid_rms=1.7),
        },
    },
]


for case in CASES:
    compare_case(case)

mpi.report("Worm-F self-energy comparison tests passed.")

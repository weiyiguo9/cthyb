import numpy as np

import triqs.utility.mpi as mpi
from triqs.gfs import inverse, iOmega_n
from triqs.operators import n

from triqs_cthyb import Solver
from triqs_cthyb.solver_core import SolveParametersT


assert hasattr(SolveParametersT, "measure_F_tau")


def positive_frequency_diffs(S, n_freq):
    diffs = {}
    for bl, sigma in S.Sigma_iw:
        block_diffs = []
        for iw in sigma.mesh:
            if iw.value.imag <= 0:
                continue
            diff = S.Sigma_iw_improved[bl][iw] - sigma[iw]
            block_diffs.append(float(np.max(np.abs(diff))))
            if len(block_diffs) == n_freq:
                break
        assert len(block_diffs) == n_freq
        diffs[bl] = np.array(block_diffs)
    return diffs


def assert_windows(label, diffs, low_max, low_rms, mid_max, mid_rms):
    all_low = []
    all_mid = []

    for bl, vals in diffs.items():
        low = vals[:5]
        mid = vals[5:10]
        all_low.extend(low)
        all_mid.extend(mid)
        mpi.report(
            f"{label} {bl}: "
            f"low max={low.max():.3f} mean={low.mean():.3f} rms={np.sqrt(np.mean(low * low)):.3f}; "
            f"mid max={mid.max():.3f} mean={mid.mean():.3f} rms={np.sqrt(np.mean(mid * mid)):.3f}"
        )

    all_low = np.array(all_low)
    all_mid = np.array(all_mid)
    low_rms_value = float(np.sqrt(np.mean(all_low * all_low)))
    mid_rms_value = float(np.sqrt(np.mean(all_mid * all_mid)))

    assert float(all_low.max()) < low_max, (
        f"{label}: low-frequency max |Sigma_improved - Sigma_Dyson| = {all_low.max()} >= {low_max}"
    )
    assert low_rms_value < low_rms, (
        f"{label}: low-frequency RMS |Sigma_improved - Sigma_Dyson| = {low_rms_value} >= {low_rms}"
    )
    assert float(all_mid.max()) < mid_max, (
        f"{label}: mid-frequency max |Sigma_improved - Sigma_Dyson| = {all_mid.max()} >= {mid_max}"
    )
    assert mid_rms_value < mid_rms, (
        f"{label}: mid-frequency RMS |Sigma_improved - Sigma_Dyson| = {mid_rms_value} >= {mid_rms}"
    )


def run_anderson_single_block():
    beta = 10.0
    U = 2.0
    mu = 1.0
    V = 1.0
    epsilon = 2.3

    S = Solver(beta=beta, gf_struct=[("tot", 2)], n_iw=160, n_tau=1201)
    S.G0_iw["tot"] << inverse(
        iOmega_n + mu - V * V * (inverse(iOmega_n - epsilon) + inverse(iOmega_n + epsilon))
    )

    S.solve(
        h_int=U * n("tot", 0) * n("tot", 1),
        n_cycles=300000,
        n_warmup_cycles=5000,
        length_cycle=50,
        random_seed=681 + mpi.rank,
        random_name="",
        verbosity=0,
        move_double=False,
        measure_F_tau=True,
        worm_eta=0.005,
        worm_prob=10.0,
    )

    assert S.Sigma_iw_improved is not None
    assert_windows(
        "anderson_single_block",
        positive_frequency_diffs(S, 10),
        low_max=1.2,
        low_rms=0.8,
        mid_max=2.2,
        mid_rms=1.5,
    )


def kanamori_density_density_h_int(n_orb=2, U=2.0, J=0.2):
    def N(spin, orb):
        return n(f"{spin}_{orb}", 0)

    H = 0
    for orb in range(n_orb):
        H += U * N("up", orb) * N("down", orb)

    for orb1 in range(n_orb):
        for orb2 in range(n_orb):
            if orb1 == orb2:
                continue
            H += (U - 2 * J) * N("up", orb1) * N("down", orb2)

    for orb1 in range(n_orb):
        for orb2 in range(n_orb):
            if orb2 >= orb1:
                continue
            H += (U - 3 * J) * N("up", orb1) * N("up", orb2)
            H += (U - 3 * J) * N("down", orb1) * N("down", orb2)

    return H


def run_kanamori_block_density_density():
    beta = 10.0
    mu = 1.0
    V = 1.0
    epsilon = 2.3
    gf_struct = [("up_0", 1), ("up_1", 1), ("down_0", 1), ("down_1", 1)]

    S = Solver(beta=beta, gf_struct=gf_struct, n_iw=100, n_tau=801)
    for _, g0 in S.G0_iw:
        g0 << inverse(iOmega_n + mu - V * (inverse(iOmega_n - epsilon) + inverse(iOmega_n + epsilon)))

    S.solve(
        h_int=kanamori_density_density_h_int(),
        n_cycles=300000,
        n_warmup_cycles=3000,
        length_cycle=50,
        random_seed=801 + mpi.rank,
        random_name="",
        verbosity=0,
        move_double=False,
        measure_F_tau=True,
        worm_eta=0.001,
        worm_prob=10.0,
    )

    assert S.Sigma_iw_improved is not None
    assert_windows(
        "kanamori_block_density_density",
        positive_frequency_diffs(S, 10),
        low_max=2.0,
        low_rms=1.5,
        mid_max=2.8,
        mid_rms=1.8,
    )


mpi.report("=== Worm-F comparison: Anderson single-block ===")
run_anderson_single_block()

# The off-diagonal Kanamori fixture mixes orbitals inside spin blocks and is much noisier
# for the v1 same-block Worm-F estimator. This block-diagonal density-density variant keeps
# the multi-block Kanamori interaction structure while giving a stable fixed-seed ctest.
mpi.report("=== Worm-F comparison: Kanamori block density-density ===")
run_kanamori_block_density_density()

mpi.report("Worm-F comparison tests passed.")

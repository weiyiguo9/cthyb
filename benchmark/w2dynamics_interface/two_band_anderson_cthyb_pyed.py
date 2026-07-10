#!/usr/bin/env python3
"""Compare two-orbital Worm-F against exact diagonalization.

The model has two correlated impurity orbitals and, optionally, one bath site
per impurity orbital and spin.  Setting V0=V1=0 gives the two-level Hubbard atom.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from pyed.TriqsExactDiagonalization import TriqsExactDiagonalization
from triqs.gfs import Gf, MeshImFreq, MeshImTime, iOmega_n, inverse
from triqs.operators import c, c_dag, n
from triqs_cthyb import Solver
from triqs_cthyb.solver_core import SolveParametersT


SPINS = ("up", "dn")
ORBS = (0, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--Up", type=float, default=2.5)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--eps-imp0", type=float, default=-0.15)
    parser.add_argument("--eps-imp1", type=float, default=0.25)
    parser.add_argument("--eps-bath0", type=float, default=-0.35)
    parser.add_argument("--eps-bath1", type=float, default=0.45)
    parser.add_argument("--V0", type=float, default=0.8)
    parser.add_argument("--V1", type=float, default=0.65)
    parser.add_argument("--n-iw", type=int, default=80)
    parser.add_argument("--n-tau", type=int, default=801)
    parser.add_argument("--n-cycles", type=int, default=100_000)
    parser.add_argument("--n-warmup-cycles", type=int, default=5_000)
    parser.add_argument("--length-cycle", type=int, default=50)
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--worm-eta", type=float, default=0.001)
    parser.add_argument("--worm-prob", type=float, default=10.0)
    parser.add_argument("--verbosity", type=int, default=0)
    parser.add_argument("--head-n", type=int, default=5)
    return parser.parse_args()


def add_density_density_interactions(U: float, Up: float):
    h_int = U * n("up", 0) * n("dn", 0)
    h_int += U * n("up", 1) * n("dn", 1)
    for s0 in SPINS:
        for s1 in SPINS:
            h_int += Up * n(s0, 0) * n(s1, 1)
    return h_int


def build_full_hamiltonian(args: argparse.Namespace, mu: float):
    eps_imp = [args.eps_imp0, args.eps_imp1]
    eps_bath = [args.eps_bath0, args.eps_bath1]
    V = [args.V0, args.V1]

    h = add_density_density_interactions(args.U, args.Up)
    for spin in SPINS:
        for orb in ORBS:
            bath_orb = 2 + orb
            h += (eps_imp[orb] - mu) * n(spin, orb)
            h += eps_bath[orb] * n(spin, bath_orb)
            h += V[orb] * (
                c_dag(spin, orb) * c(spin, bath_orb)
                + c_dag(spin, bath_orb) * c(spin, orb)
            )
    return h


def make_exact_objects(args: argparse.Namespace, mu: float):
    h_full = build_full_hamiltonian(args, mu)
    h_int = add_density_density_interactions(args.U, args.Up)
    fundamental_ops = [c(spin, orb) for spin in SPINS for orb in range(4)]
    ed = TriqsExactDiagonalization(h_full, fundamental_ops, args.beta)

    mesh = MeshImFreq(beta=args.beta, statistic="Fermion", n_iw=args.n_iw)
    tau_mesh = MeshImTime(args.beta, "Fermion", args.n_tau)
    exact = {}

    for spin in SPINS:
        for orb in ORBS:
            key = (spin, orb)
            g_iw = Gf(mesh=mesh, target_shape=(1, 1))
            f_iw = Gf(mesh=mesh, target_shape=(1, 1))
            g_tau = Gf(mesh=tau_mesh, target_shape=(1, 1))
            f_tau = Gf(mesh=tau_mesh, target_shape=(1, 1))
            c_op = c(spin, orb)
            cd_op = c_dag(spin, orb)
            q_op = c_op * h_int - h_int * c_op
            ed.set_g2_iwn(g_iw[0, 0], c_op, cd_op)
            ed.set_g2_tau(g_tau[0, 0], c_op, cd_op)
            ed.set_g2_iwn(f_iw[0, 0], q_op, cd_op)
            ed.set_g2_tau(f_tau[0, 0], q_op, cd_op)
            exact[key] = {"G_iw": g_iw, "F_iw": f_iw, "G_tau": g_tau, "F_tau": f_tau}

    n_imp = 0.0
    for spin in SPINS:
        for orb in ORBS:
            n_imp += np.real(ed.get_expectation_value(n(spin, orb)))

    return h_int, exact, {
        "Z": float(ed.get_partition_function()),
        "free_energy": float(ed.get_free_energy()),
        "N_imp": float(n_imp),
    }


def run_cthyb(args: argparse.Namespace, mu: float, h_int):
    if not hasattr(SolveParametersT, "measure_F_tau_worm"):
        raise RuntimeError("This triqs_cthyb build has no measure_F_tau_worm support")
    if not hasattr(SolveParametersT, "measure_F_tau_partition"):
        raise RuntimeError("This triqs_cthyb build has no measure_F_tau_partition support")
    if not hasattr(SolveParametersT, "measure_F_l_worm"):
        raise RuntimeError("This triqs_cthyb build has no measure_F_l_worm support")
    if not hasattr(SolveParametersT, "measure_F_l_partition"):
        raise RuntimeError("This triqs_cthyb build has no measure_F_l_partition support")

    eps_imp = [args.eps_imp0, args.eps_imp1]
    eps_bath = [args.eps_bath0, args.eps_bath1]
    V = [args.V0, args.V1]

    solver = Solver(
        beta=args.beta,
        gf_struct=[["up", 2], ["dn", 2]],
        n_iw=args.n_iw,
        n_tau=args.n_tau,
    )

    for spin in SPINS:
        for orb in ORBS:
            delta = V[orb] * V[orb] * inverse(iOmega_n - eps_bath[orb])
            solver.G0_iw[spin][orb, orb] << inverse(iOmega_n + mu - eps_imp[orb] - delta)

    t0 = time.time()
    solver.solve(
        h_int=h_int,
        n_cycles=args.n_cycles,
        n_warmup_cycles=args.n_warmup_cycles,
        length_cycle=args.length_cycle,
        random_seed=args.seed,
        random_name="",
        verbosity=args.verbosity,
        measure_density_matrix=True,
        measure_F_tau_worm=True,
        measure_F_tau_partition=True,
        measure_F_l_worm=True,
        measure_F_l_partition=True,
        time_invariance=True,
        use_norm_as_weight=True,
        worm_eta=args.worm_eta,
        worm_prob=args.worm_prob,
        move_double=False,
    )

    n_imp = 0.0
    for spin in SPINS:
        n_imp += np.real(np.trace(solver.orbital_occupations[spin]))

    return solver, {
        "seconds": time.time() - t0,
        "average_sign": float(np.real(solver.average_sign)),
        "N_imp": float(n_imp),
    }


def positive_head(mesh, head_n: int):
    out = []
    for iw in mesh:
        if iw.value.imag > 0:
            out.append(iw)
            if len(out) == head_n:
                break
    return out


def metric(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.max()), float(np.sqrt(np.mean(arr * arr)))


def fmt(z: complex) -> str:
    return f"{z.real:+.8e}{z.imag:+.8e}j"


def main() -> None:
    args = parse_args()
    mu = args.mu if args.mu is not None else args.U / 2.0 + args.Up
    h_int, exact, ed_obs = make_exact_objects(args, mu)
    solver, cthyb_obs = run_cthyb(args, mu, h_int)

    print("model", {**vars(args), "mu_used": mu})
    print(
        "imports",
        {
            "cthyb_F_support": hasattr(SolveParametersT, "measure_F_tau_worm"),
            "cthyb_F_partition_support": hasattr(SolveParametersT, "measure_F_tau_partition"),
            "cthyb_F_l_worm_support": hasattr(SolveParametersT, "measure_F_l_worm"),
            "cthyb_F_l_partition_support": hasattr(SolveParametersT, "measure_F_l_partition"),
        },
    )
    print("pyed", ed_obs)
    print("cthyb", cthyb_obs)
    print("cthyb_hartree", {bl: solver.Sigma_Hartree[bl].tolist() for bl in solver.Sigma_Hartree})

    all_metrics = []
    mesh = next(iter(exact.values()))["G_iw"].mesh
    iws = positive_head(mesh, args.head_n)

    for spin in SPINS:
        for orb in ORBS:
            key = (spin, orb)
            component_rows = []
            for iw in iws:
                g_ref = exact[key]["G_iw"][iw][0, 0]
                f_ref = exact[key]["F_iw"][iw][0, 0]
                sigma_ref = f_ref / g_ref
                g_ct = solver.G_iw[spin][iw][orb, orb]
                f_ct = solver.F_iw[spin][iw][orb, orb]
                f_partition_ct = solver.F_iw_partition[spin][iw][orb, orb]
                f_l_worm_ct = solver.F_iw_worm_l[spin][iw][orb, orb]
                f_l_partition_ct = solver.F_iw_partition_l[spin][iw][orb, orb]
                sigma_dyson = solver.Sigma_iw[spin][iw][orb, orb]
                sigma_improved = solver.Sigma_iw_improved[spin][iw][orb, orb]
                sigma_improved_partition = solver.Sigma_iw_improved_partition[spin][iw][orb, orb]
                sigma_improved_worm_l = solver.Sigma_iw_improved_worm_l[spin][iw][orb, orb]
                sigma_improved_partition_l = solver.Sigma_iw_improved_partition_l[spin][iw][orb, orb]
                component_rows.append(
                    (
                        iw,
                        g_ref,
                        g_ct,
                        f_ref,
                        f_ct,
                        f_partition_ct,
                        f_l_worm_ct,
                        f_l_partition_ct,
                        sigma_ref,
                        sigma_dyson,
                        sigma_improved,
                        sigma_improved_partition,
                        sigma_improved_worm_l,
                        sigma_improved_partition_l,
                    )
                )

            dg = [abs(row[2] - row[1]) for row in component_rows]
            df = [abs(row[4] - row[3]) for row in component_rows]
            df_partition = [abs(row[5] - row[3]) for row in component_rows]
            df_l_worm = [abs(row[6] - row[3]) for row in component_rows]
            df_l_partition = [abs(row[7] - row[3]) for row in component_rows]
            ds_dyson = [abs(row[9] - row[8]) for row in component_rows]
            ds_improved = [abs(row[10] - row[8]) for row in component_rows]
            ds_improved_partition = [abs(row[11] - row[8]) for row in component_rows]
            ds_improved_worm_l = [abs(row[12] - row[8]) for row in component_rows]
            ds_improved_partition_l = [abs(row[13] - row[8]) for row in component_rows]
            summary = {
                "component": f"{spin}{orb}",
                "G_max": metric(dg)[0],
                "G_rms": metric(dg)[1],
                "F_max": metric(df)[0],
                "F_rms": metric(df)[1],
                "F_partition_max": metric(df_partition)[0],
                "F_partition_rms": metric(df_partition)[1],
                "F_l_worm_max": metric(df_l_worm)[0],
                "F_l_worm_rms": metric(df_l_worm)[1],
                "F_l_partition_max": metric(df_l_partition)[0],
                "F_l_partition_rms": metric(df_l_partition)[1],
                "Sigma_dyson_max": metric(ds_dyson)[0],
                "Sigma_dyson_rms": metric(ds_dyson)[1],
                "Sigma_improved_max": metric(ds_improved)[0],
                "Sigma_improved_rms": metric(ds_improved)[1],
                "Sigma_improved_partition_max": metric(ds_improved_partition)[0],
                "Sigma_improved_partition_rms": metric(ds_improved_partition)[1],
                "Sigma_improved_worm_l_max": metric(ds_improved_worm_l)[0],
                "Sigma_improved_worm_l_rms": metric(ds_improved_worm_l)[1],
                "Sigma_improved_partition_l_max": metric(ds_improved_partition_l)[0],
                "Sigma_improved_partition_l_rms": metric(ds_improved_partition_l)[1],
            }
            all_metrics.append(summary)
            print("component_metrics", summary)

            (
                iw0,
                g_ref,
                g_ct,
                f_ref,
                f_ct,
                f_partition_ct,
                f_l_worm_ct,
                f_l_partition_ct,
                sigma_ref,
                sigma_dyson,
                sigma_improved,
                sigma_improved_partition,
                sigma_improved_worm_l,
                sigma_improved_partition_l,
            ) = component_rows[0]
            print(f"head0 component={spin}{orb} iw={iw0.value}")
            print(f"  G_ed={fmt(g_ref)} G_cthyb={fmt(g_ct)} dG={fmt(g_ct - g_ref)}")
            print(f"  F_ed={fmt(f_ref)} F_cthyb={fmt(f_ct)} dF={fmt(f_ct - f_ref)}")
            print(f"  F_partition={fmt(f_partition_ct)} dF_partition={fmt(f_partition_ct - f_ref)}")
            print(f"  F_l_worm={fmt(f_l_worm_ct)} dF_l_worm={fmt(f_l_worm_ct - f_ref)}")
            print(f"  F_l_partition={fmt(f_l_partition_ct)} dF_l_partition={fmt(f_l_partition_ct - f_ref)}")
            print(
                f"  Sigma_ed={fmt(sigma_ref)} "
                f"Sigma_dyson={fmt(sigma_dyson)} "
                f"Sigma_improved={fmt(sigma_improved)} "
                f"Sigma_improved_partition={fmt(sigma_improved_partition)} "
                f"Sigma_improved_worm_l={fmt(sigma_improved_worm_l)} "
                f"Sigma_improved_partition_l={fmt(sigma_improved_partition_l)}"
            )

    print(
        "aggregate_first_head",
        {
            "G_max": max(m["G_max"] for m in all_metrics),
            "F_max": max(m["F_max"] for m in all_metrics),
            "F_partition_max": max(m["F_partition_max"] for m in all_metrics),
            "F_l_worm_max": max(m["F_l_worm_max"] for m in all_metrics),
            "F_l_partition_max": max(m["F_l_partition_max"] for m in all_metrics),
            "Sigma_dyson_max": max(m["Sigma_dyson_max"] for m in all_metrics),
            "Sigma_improved_max": max(m["Sigma_improved_max"] for m in all_metrics),
            "Sigma_improved_partition_max": max(m["Sigma_improved_partition_max"] for m in all_metrics),
            "Sigma_improved_worm_l_max": max(m["Sigma_improved_worm_l_max"] for m in all_metrics),
            "Sigma_improved_partition_l_max": max(m["Sigma_improved_partition_l_max"] for m in all_metrics),
        },
    )


if __name__ == "__main__":
    main()

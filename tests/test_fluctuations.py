"""Automated numerical tests for closed, open, marginal, and multi-partite fluctuation theorems."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # Run headlessly without blocking on plt.show()

import numpy as np
import qutip as qt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    bayes_trajectory_closed_system,
    bayes_trajectory_ift_comparison,
    bayes_trajectory_open_system,
    verify_closed_dft,
    verify_ift,
    verify_marginal_dft,
    verify_marginal_ift,
    verify_open_dft,
    verify_open_ift,
)


def test_closed_qubit_dft_and_ift():
    """Closed coherent qubit must satisfy DFT and IFT to machine precision."""
    H0 = 0.5 * qt.sigmax()
    Hf = 1.5 * qt.sigmay()
    U = (-1j * (0.6 * qt.sigmax() + 0.8 * qt.sigmay())).expm()

    rho_th = (-1.5 * H0).expm()
    rho_th /= rho_th.tr()
    U_coh = (-1j * (np.pi / 5.0) * qt.sigmay()).expm()
    rho0 = U_coh * rho_th * U_coh.dag()

    beta = 1.1
    res = bayes_trajectory_closed_system(H0, Hf, U, rho0, beta)
    dft = verify_closed_dft(res, beta, print_diagnostics=False)
    ift = verify_ift(res["df_traj"], beta, plot=False)

    assert np.isclose(res["df_traj"]["p_gamma"].sum(), 1.0, atol=1e-12)
    assert np.max(np.abs(dft["lhs_vals"] - dft["rhs_vals"])) < 1e-12
    assert ift["relative_error"] < 1e-12


def test_closed_pure_initial_state_no_nan():
    """Rank-1 pure initial states must not produce NaN in IFT or marginal grouping."""
    H0 = -5.0 * qt.sigmax()
    Hf = -5.0 * qt.sigmay()
    U = (-1j * (np.pi / 3.0) * qt.sigmaz()).expm()

    psi0 = (qt.basis(2, 0) + 1j * qt.basis(2, 1)).unit()
    rho0 = psi0 * psi0.dag()

    res = bayes_trajectory_closed_system(H0, Hf, U, rho0, beta=0.2)
    ift = verify_ift(res["df_traj"], beta=0.2, plot=False)

    assert np.isfinite(ift["IFT_value"])
    assert abs(ift["IFT_value"] - 1.0) < 1e-12


def test_open_system_marginals_and_second_law():
    """Open qubit + bath must satisfy DFT, IFT, Marginal DFTs, and Generalized 2nd Law."""
    sx, sy, sz, I2 = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.qeye(2)
    H_S0, H_Sf, H_R = 0.5 * sx, 0.5 * sy, 0.75 * sz

    H_tot = qt.tensor(H_S0, I2) + qt.tensor(I2, H_R) + 0.6 * qt.tensor(sx, sx)
    U_SR = (-1j * 1.3 * H_tot).expm()

    rho_th = (-1.7 * H_S0).expm()
    rho_th /= rho_th.tr()
    rho0_S = (-1j * (np.pi / 5.0) * sy).expm() * rho_th * (1j * (np.pi / 5.0) * sy).expm()
    beta = 0.75

    res = bayes_trajectory_open_system(H_S0, H_Sf, H_R, U_SR, rho0_S, beta)
    dft = verify_open_dft(res, beta, print_diagnostics=False)
    ift = verify_open_ift(res, beta)
    marginals = verify_marginal_dft(res, beta)
    marg_ift = verify_marginal_ift(res, beta)
    _, ift_comp = bayes_trajectory_ift_comparison(H_S0, H_Sf, H_R, U_SR, rho0_S, beta)

    assert np.max(np.abs(dft["distance"])) < 1e-12
    assert abs(ift["ift_value"] - 1.0) < 1e-12
    assert ift["dissipated_work"] >= -1e-12
    assert abs(marg_ift - 1.0) < 1e-12
    assert abs(ift_comp - 1.0) < 1e-12

    for key in ["W", "C", "A", "W_C", "W_A", "C_A"]:
        df_m = marginals[key]
        assert np.allclose(df_m["LHS"], df_m["RHS"], atol=1e-12)


def test_multipartite_two_qubit_open_system():
    """Multi-partite system dims [[2, 2], [2, 2]] must partial-trace reservoir cleanly."""
    sx, sy, sz, I2 = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.qeye(2)
    H_S0 = 0.4 * qt.tensor(sx, I2) + 0.3 * qt.tensor(sz, sz)
    H_Sf = 0.5 * qt.tensor(sy, I2) + 0.3 * qt.tensor(sz, sz)
    H_R = 0.6 * sz

    H_tot = qt.tensor(H_S0, I2) + qt.tensor(I2, I2, H_R) + 0.5 * qt.tensor(sx, I2, sx)
    U_SR = (-1j * 0.9 * H_tot).expm()

    rho0_S = (-1.2 * H_S0).expm()
    rho0_S /= rho0_S.tr()

    res = bayes_trajectory_open_system(H_S0, H_Sf, H_R, U_SR, rho0_S, beta=0.8)
    ift = verify_open_ift(res, beta=0.8)

    assert len(res["df_traj"]) == (4**4) * (2**2)
    assert abs(ift["ift_value"] - 1.0) < 1e-12
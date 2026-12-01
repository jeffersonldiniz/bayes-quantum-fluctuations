"""Example 02: Open Driven Qubit, Second Law Breakdown, and Failure of Classical Crooks.

Simulates a driven system qubit S transiently coupled to a thermal qubit bath R
via V_SR(t) = g * sin(pi * t / tau) * (sigma_x (x) sigma_x). Verifies:
  1. 6-index Open-System Detailed Fluctuation Theorem (DFT)
  2. Generalized Integral Fluctuation Theorem (IFT) vs. Standard Jarzynski failure
  3. Generalized Second Law (<W> >= <Delta f_neq>)
  4. Breakdown of Classical Crooks relation and restoration via Marginal DFTs (W, C, A)
"""

# %% [1] Setup imports
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt

REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    bayes_trajectory_ift_comparison,
    bayes_trajectory_open_system,
    verify_marginal_dft,
    verify_marginal_ift,
    verify_open_dft,
    verify_open_ift,
)

# %% [2] Define System, Reservoir, and transient System-Reservoir interaction
sx = qt.sigmax()
sy = qt.sigmay()
sz = qt.sigmaz()
I2 = qt.qeye(2)

H_S_0 = 0.5 * sx
H_S_f = 0.5 * sy
H_R = 0.75 * sz

coupling_g = 0.8
tau = 2.0


def H_SR_forward(t: float, tau: float = 2.0, g: float = 0.8) -> qt.Qobj:
    """Global Hamiltonian with sine-envelope coupling vanishing at t=0 and t=tau."""
    H_S_t = (1.0 - t / tau) * H_S_0 + (t / tau) * H_S_f
    H_local = qt.tensor(H_S_t, I2) + qt.tensor(I2, H_R)
    V_SR_t = g * np.sin(np.pi * t / tau) * qt.tensor(sx, sx)
    return H_local + V_SR_t


U_SR_forward = qt.propagator(
    H_SR_forward,
    tau,
    args={"tau": tau, "g": coupling_g},
    options={"atol": 1e-12, "rtol": 1e-12},
)

# %% [3] Prepare non-equilibrium coherent initial state for S & bath inverse temperature
p0_beta_prep = 0.85
eigvals_H0, _ = H_S_0.eigenstates()
beta_prep = np.log(p0_beta_prep / (1.0 - p0_beta_prep)) / float(eigvals_H0[-1] - eigvals_H0[0])

rho_th_prep = (-beta_prep * H_S_0).expm()
rho_th_prep = rho_th_prep / rho_th_prep.tr()

U_coh = (-1j * (np.pi / 5.0) * sy).expm()
rho0_S = U_coh * rho_th_prep * U_coh.dag()

p0_beta_bath = 0.75
eigvals_HR, _ = H_R.eigenstates()
beta_bath = np.log(p0_beta_bath / (1.0 - p0_beta_bath)) / float(eigvals_HR[-1] - eigvals_HR[0])

# %% [4] Run 6-index Open-System Bayesian Trajectory Engine & DFT/IFT Diagnostics
result_open = bayes_trajectory_open_system(
    H_S_initial=H_S_0,
    H_S_final=H_S_f,
    H_R=H_R,
    U_SR=U_SR_forward,
    rho_S_initial=rho0_S,
    beta=beta_bath,
)

verify_open_dft(result_open, beta_bath)
verify_open_ift(result_open, beta_bath)

jarzynski_std, ift_gen = bayes_trajectory_ift_comparison(
    H_S_0, H_S_f, H_R, U_SR_forward, rho0_S, beta_bath
)
print("\n=== Standard Jarzynski vs. Generalized Bayesian IFT ===")
print(f"Standard Jarzynski <exp[-beta(W - dF_eq)]> : {jarzynski_std:.10f}  (deviates from 1!)")
print(f"Generalized IFT    <exp[-beta(W - df_neq)]>  : {ift_gen:.15f}  (exact = 1)")

# %% [5] Marginal DFTs: Breakdown of Classical Crooks & Information Corrections
marginals = verify_marginal_dft(result_open, beta_bath)
verify_marginal_ift(result_open, beta_bath)

df_W = marginals["W"]
plt.figure(figsize=(9.5, 5.5))
plt.plot(
    df_W["W"],
    df_W["Baseline"],
    "r--",
    lw=2.2,
    label=r"Classical Crooks: $\beta(W - \Delta F_{\mathrm{eq}})$",
)
plt.scatter(
    df_W["W"],
    df_W["LHS"],
    color="black",
    s=110,
    zorder=5,
    label=r"Measured LHS: $\ln[P(W) / P^*(-W)]$",
)
plt.scatter(
    df_W["W"],
    df_W["RHS"],
    facecolors="none",
    edgecolors="royalblue",
    marker="X",
    s=190,
    lw=2.2,
    zorder=6,
    label=r"Generalized RHS: $\beta(W - \Delta F_{\mathrm{eq}}) + \ln\langle e^{-(C+A)}\rangle_{W,\mathrm{bwd}}$",
)
plt.xlabel("Stochastic Work $W$")
plt.ylabel(r"Log-Probability Ratio $\ln[P(W)/P^*(-W)]$")
plt.title("Marginal Detailed Fluctuation Theorem: Breakdown of Classical Crooks")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [6] Plot Marginal Fluctuation Relations for Coherence (C) and Athermality (A)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

for ax, key, sym in zip(axes, ["C", "A"], ["C", "A"]):
    df_var = marginals[key]
    ax.plot(df_var[key], df_var["Baseline"], "r--", lw=2.2, label=rf"Baseline: $-{sym}$")
    ax.scatter(
        df_var[key],
        df_var["LHS"],
        color="black",
        s=100,
        zorder=5,
        label=rf"Measured: $\ln[P({sym})/P^*(-{sym})]$",
    )
    ax.scatter(
        df_var[key],
        df_var["RHS"],
        facecolors="none",
        edgecolors="royalblue",
        marker="X",
        s=180,
        lw=2.2,
        zorder=6,
        label="Generalized RHS",
    )
    ax.set_xlabel(f"Stochastic {('Coherence' if key == 'C' else 'Athermality')} ${sym}$")
    ax.set_ylabel("Log-Probability Ratio")
    ax.set_title(f"Marginal DFT for {('Coherence' if key == 'C' else 'Athermality')}")
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.show()
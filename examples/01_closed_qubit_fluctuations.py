"""Example 01: Trajectory-level Fluctuation Theorems in a Closed Driven Qubit.

Demonstrates the 4-index Bayesian quantum trajectory network gamma = (i, m, j, n)
for a thermally isolated qubit driven between non-commuting Hamiltonians (sigma_x -> sigma_y),
initialized in a state carrying both quantum coherence and population athermality.
"""

# %% [1] Setup imports and resolve repository root dynamically
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt

REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    bayes_trajectory_closed_system,
    verify_closed_dft,
    verify_ift,
)

# %% [2] Define non-commuting initial and final Hamiltonians & linear ramp propagator
sx = qt.sigmax()
sy = qt.sigmay()

H_0 = 0.5 * sx
H_f = 1.5 * sy
tau = 1.0


def H_forward(t: float, tau: float = 1.0) -> qt.Qobj:
    """Linear driving protocol H(t) = (1 - t/tau) H_0 + (t/tau) H_f."""
    return (1.0 - t / tau) * H_0 + (t / tau) * H_f


# High-precision ODE tolerances ensure machine-precision fluctuation theorem residuals
U_forward = qt.propagator(
    H_forward,
    tau,
    args={"tau": tau},
    options={"atol": 1e-12, "rtol": 1e-12},
)

# %% [3] Prepare initial state with BOTH coherence and athermality
p0_beta_prep = 0.85
eigvals_H0, _ = H_0.eigenstates()
gap_H0 = float(eigvals_H0[-1] - eigvals_H0[0])

beta_prep = np.log(p0_beta_prep / (1.0 - p0_beta_prep)) / gap_H0
rho_th_prep = (-beta_prep * H_0).expm()
rho_th_prep = rho_th_prep / rho_th_prep.tr()

# Rotate around Y to inject coherence in the eigenbasis of H_0 while preserving spectrum
theta_coh = np.pi / 5.0
U_coh = (-1j * theta_coh * sy).expm()
rho0 = U_coh * rho_th_prep * U_coh.dag()

# Reference bath inverse temperature (distinct from preparation temperature -> athermality)
p0_beta_bath = 0.75
beta_bath = np.log(p0_beta_bath / (1.0 - p0_beta_bath)) / gap_H0

print(f"Preparation inverse temperature (beta_prep) : {beta_prep:.6f}")
print(f"Reference bath inverse temperature (beta)   : {beta_bath:.6f}")

# %% [4] Evaluate 4-index Bayesian trajectory distribution & verify Detailed FT
result = bayes_trajectory_closed_system(
    H_initial=H_0,
    H_final=H_f,
    U=U_forward,
    rho_initial=rho0,
    beta=beta_bath,
)

df_traj = result["df_traj"]
print("\nActive trajectories (p_gamma > 1e-12):")
print(df_traj[df_traj["p_gamma"] > 1e-12].to_string(index=False))

verify_closed_dft(result, beta_bath)

# %% [5] Plot forward and backward marginal distributions for Work, Coherence, and Athermality
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

fwd_specs = [
    (result["df_work"], "W", "Work distribution", "W", "P(W)"),
    (result["df_coh"], "C", "Coherence distribution", "C", "P(C)"),
    (result["df_atherm"], "A", "Athermality distribution", "A", "P(A)"),
]
bwd_specs = [
    (result["df_work_bwd"], "W_bwd", "Work distribution (backward)", "W", "P*(W)"),
    (result["df_coh_bwd"], "C_bwd", "Coherence distribution (backward)", "C", "P*(C)"),
    (result["df_atherm_bwd"], "A_bwd", "Athermality distribution (backward)", "A", "P*(A)"),
]

for col_idx, (df_dist, x_col, title, xlabel, ylabel) in enumerate(fwd_specs):
    axes[0, col_idx].stem(df_dist[x_col], df_dist["p_gamma"])
    axes[0, col_idx].set_title(title)
    axes[0, col_idx].set_xlabel(xlabel)
    axes[0, col_idx].set_ylabel(ylabel)
    axes[0, col_idx].grid(True, alpha=0.3)

for col_idx, (df_dist, x_col, title, xlabel, ylabel) in enumerate(bwd_specs):
    axes[1, col_idx].stem(df_dist[x_col], df_dist["p_gamma_bwd"])
    axes[1, col_idx].set_title(title)
    axes[1, col_idx].set_xlabel(xlabel)
    axes[1, col_idx].set_ylabel(ylabel)
    axes[1, col_idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [6] Verify Generalized Integral Fluctuation Theorem (IFT)
verify_ift(df_traj, beta_bath)
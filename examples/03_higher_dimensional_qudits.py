"""Example 03: Higher-Dimensional & Multi-Partite Quantum Systems (Qutrit & Two Qubits).

Showcases the dimension-agnostic architecture of `bayes_module`:
  - Part A: Closed spin-1 Qutrit (d = 3, 81 trajectories) with quadrupole-like driving.
  - Part B: Interacting Two-Qubit System (d_S = 4) coupled to a Thermal Qubit Bath (d_R = 2,
            1024 trajectories), validating multi-partite partial trace and Generalized 2nd Law.
"""

# %% [1] Setup imports
from pathlib import Path
import sys

import numpy as np
import qutip as qt

REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    bayes_trajectory_closed_system,
    bayes_trajectory_open_system,
    verify_closed_dft,
    verify_ift,
    verify_open_dft,
    verify_open_ift,
)

# %% [2] PART A — Closed Driven Spin-1 Qutrit (d = 3, 3^4 = 81 trajectories)
print("==========================================================")
print(" PART A: Closed Driven Spin-1 Qutrit (d = 3)")
print("==========================================================")

Jx = qt.jmat(1, "x")
Jy = qt.jmat(1, "y")
Jz = qt.jmat(1, "z")

# Non-commuting spin-1 Hamiltonians with anharmonic quadrupole shift
H0_qutrit = 0.8 * Jx + 0.2 * (Jz * Jz)
Hf_qutrit = 1.2 * Jy - 0.15 * (Jx * Jx)
tau_qutrit = 1.2


def H_qutrit_drive(t: float, tau: float = 1.2) -> qt.Qobj:
    return (1.0 - t / tau) * H0_qutrit + (t / tau) * Hf_qutrit


U_qutrit = qt.propagator(
    H_qutrit_drive,
    tau_qutrit,
    args={"tau": tau_qutrit},
    options={"atol": 1e-12, "rtol": 1e-12},
)

beta_prep_3 = 1.4
beta_bath_3 = 0.7
rho_th_3 = (-beta_prep_3 * H0_qutrit).expm()
rho_th_3 = rho_th_3 / rho_th_3.tr()

U_coh_3 = (-1j * (np.pi / 4.0) * Jy).expm()
rho0_qutrit = U_coh_3 * rho_th_3 * U_coh_3.dag()

res_qutrit = bayes_trajectory_closed_system(
    H_initial=H0_qutrit,
    H_final=Hf_qutrit,
    U=U_qutrit,
    rho_initial=rho0_qutrit,
    beta=beta_bath_3,
)

print(f"Total qutrit trajectories evaluated: {len(res_qutrit['df_traj'])}")
verify_closed_dft(res_qutrit, beta_bath_3, print_diagnostics=False)
verify_ift(res_qutrit["df_traj"], beta_bath_3, plot=True)

# %% [3] PART B — Open Interacting Two-Qubit System + Thermal Bath (d_S = 4, d_R = 2)
print("\n==========================================================")
print(" PART B: Open Interacting Two-Qubit System + Bath")
print("==========================================================")

sx, sy, sz, I2 = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.qeye(2)
I_S = qt.tensor(I2, I2)  # Preserves subsystem dims [[2, 2], [2, 2]]

# Ising-coupled 2-qubit system driven from transverse X to transverse Y field
H_S_0 = 0.5 * qt.tensor(sx, I2) + 0.4 * qt.tensor(I2, sx) + 0.3 * qt.tensor(sz, sz)
H_S_f = 0.6 * qt.tensor(sy, I2) + 0.5 * qt.tensor(I2, sy) + 0.3 * qt.tensor(sz, sz)
H_R = 0.7 * sz

tau_open = 1.5
g_int = 0.6


def H_2qubit_bath(t: float, tau: float = 1.5, g: float = 0.6) -> qt.Qobj:
    H_S_t = (1.0 - t / tau) * H_S_0 + (t / tau) * H_S_f
    H_local = qt.tensor(H_S_t, I2) + qt.tensor(I_S, H_R)
    # Couple first system qubit to the bath qubit via transient sine envelope
    V_SR_t = g * np.sin(np.pi * t / tau) * qt.tensor(sx, I2, sx)
    return H_local + V_SR_t


U_SR_2q = qt.propagator(
    H_2qubit_bath,
    tau_open,
    args={"tau": tau_open, "g": g_int},
    options={"atol": 1e-12, "rtol": 1e-12},
)

beta_prep_2q = 1.5
beta_bath_2q = 0.8
rho_th_2q = (-beta_prep_2q * H_S_0).expm()
rho_th_2q = rho_th_2q / rho_th_2q.tr()

# Local rotations on both qubits to generate multi-partite energy coherence
U_coh_2q = qt.tensor((-1j * (np.pi / 5.0) * sy).expm(), (-1j * (np.pi / 7.0) * sz).expm())
rho0_2q = U_coh_2q * rho_th_2q * U_coh_2q.dag()

res_2q_open = bayes_trajectory_open_system(
    H_S_initial=H_S_0,
    H_S_final=H_S_f,
    H_R=H_R,
    U_SR=U_SR_2q,
    rho_S_initial=rho0_2q,
    beta=beta_bath_2q,
)

print(f"Total 2-qubit + bath trajectories evaluated: {len(res_2q_open['df_traj'])}")
verify_open_dft(res_2q_open, beta_bath_2q)
verify_open_ift(res_2q_open, beta_bath_2q)
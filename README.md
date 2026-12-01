# Bayesian Quantum Fluctuation Theorems

A Python framework based on **QuTiP** for simulating quantum Bayesian trajectory networks and verifying **Detailed (DFT)**, **Integral (IFT)**, and **Marginal Fluctuation Theorems** in driven closed and open quantum systems initialized with both **quantum coherence** and **athermality**.

---

## Physical Overview

Standard two-point measurement (TPM) protocols project the initial state onto the energy eigenbasis, erasing initial quantum coherence. Building on the Bayesian quantum network formalism introduced by [Rodrigues & Lutz (2024)](https://doi.org/10.1038/s42005-024-01548-2), this package resolves stochastic thermodynamic observables along full multi-index trajectories:

- **Closed quantum systems ($\gamma = (i, m, j, n)$):** Samples the initial density-matrix eigenstate $\vert{}i\rangle$, projects onto initial energy $\vert{}E_m^0\rangle$, tracks unitary transitions $\vert{}i\rangle \xrightarrow{U} \vert{}j\rangle$, and projects onto final energy $\vert{}E_n^f\rangle$.
- **Open quantum systems ($\gamma = (i, m, \mu, j, n, \nu)$):** Incorporates thermal bath eigenstates $\vert{}\mu\rangle \to \vert{}\nu\rangle$ under global system-reservoir unitaries $U_{SR}$ for arbitrary system/bath dimensions (qubits, qutrits, and multi-partite registers).

Along each trajectory $\gamma$, the nonequilibrium free energy difference $\Delta f_{\mathrm{neq}}(\gamma)$ decomposes into equilibrium free energy $\Delta F_{\mathrm{eq}}$, stochastic coherence $C_\gamma$, and stochastic athermality $A_\gamma$:

$$\Delta f_{\mathrm{neq}}(\gamma) = \Delta F_{\mathrm{eq}} + \frac{1}{\beta}\left(C_\gamma + A_\gamma\right)$$

satisfying the exact trajectory-level Detailed and Integral Fluctuation Theorems:

$$\frac{P_F(\gamma)}{P_B(\gamma^*)} = e^{\beta\left(W_\gamma - \Delta f_{\mathrm{neq}}(\gamma)\right)}, \qquad \left\langle e^{-\beta\left(W_\gamma - \Delta f_{\mathrm{neq}}(\gamma)\right)} \right\rangle = 1$$

---

## Repository Structure

```text
bayes-quantum-fluctuations/
├── src/
│   ├── __init__.py
│   └── bayes_module.py                       # Core trajectory engines & FT verifiers
├── examples/
│   ├── 01_closed_qubit_fluctuations.py       # Driven closed qubit: 3D DFT, stem plots & IFT
│   ├── 02_open_qubit_crooks_breakdown.py     # Open qubit + bath: 2nd Law & Crooks breakdown
│   └── 03_higher_dimensional_qudits.py       # Spin-1 qutrit (d=3) & interacting 2-qubit open system
├── tests/
│   └── test_fluctuations.py                  # Automated numerical verification suite
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone [https://github.com/jeffersonldiniz/bayes-quantum-fluctuations.git](https://github.com/jeffersonldiniz/bayes-quantum-fluctuations.git)
cd bayes-quantum-fluctuations
pip install -r requirements.txt
```

---

## Running the Examples

All scripts inside `examples/` include `# %%` cell markers so they can be executed either from the command line or interactively cell-by-cell in VS Code:

```bash
# 1. Closed driven qubit with coherence and athermality
python examples/01_closed_qubit_fluctuations.py

# 2. Open qubit coupled to a thermal bath (2nd Law & Marginal Crooks breakdown)
python examples/02_open_qubit_crooks_breakdown.py

# 3. Spin-1 qutrit (d=3) and multi-partite 2-qubit open system
python examples/03_higher_dimensional_qudits.py
```

---

## Running Automated Tests

```bash
pytest tests/
```

---

## References

This implementation is based on the theoretical framework presented in:

- Rodrigues, F. L. S., & Lutz, E. (2024). *Nonequilibrium thermodynamics of quantum coherence beyond linear response*. **Communications Physics**, 7, 61. https://doi.org/10.1038/s42005-024-01548-2
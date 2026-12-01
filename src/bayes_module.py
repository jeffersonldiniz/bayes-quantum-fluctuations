import numpy as np
import pandas as pd
import qutip as qt
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def _group_marginal(df, value_col, prob_col, decimals=12):
    """Sum trajectory probabilities grouping values within floating-point tolerance."""
    valid = df[np.isfinite(df[value_col])].copy()
    valid[value_col] = np.round(valid[value_col].astype(float), decimals)
    return valid.groupby(value_col, as_index=False)[prob_col].sum()

## Implementing the backward protocol directly in the function, instead of relying on user input. 

def bayes_trajectory_closed_system(
    H_initial,
    H_final,
    U,
    rho_initial,
    beta
):
    """
    Compute trajectory probability distribution P(gamma)
    together with stochastic thermodynamic quantities:

        W_gamma : stochastic work
        C_gamma : stochastic coherence contribution
        A_gamma : stochastic athermality contribution

    The trajectory structure is:

        gamma  = (i, m, j, n)
        gamma* = (j, n, i, m)

    where:

        i : eigenstate index of rho_initial
        m : eigenstate index of H_initial
        j : eigenstate index of rho_tf
        n : eigenstate index of H_final

    IMPORTANT

    This function computes both forward
    and backward protocols.
    """

    # =====================================================
    # Step 1 — Diagonalize operators defining trajectory nodes
    # =====================================================

    eigvals_rho0, eigvecs_rho0 = rho_initial.eigenstates()
    eigvals_rho0 = np.clip(np.real(eigvals_rho0), 0.0, None)

    eigvals_H0, eigvecs_H0 = H_initial.eigenstates()

    eigvals_Hf, eigvecs_Hf = H_final.eigenstates()


    # =====================================================
    # Step 2 — Compute dynamically evolved final state
    # =====================================================

    rho_tf = U * rho_initial * U.dag()

    eigvals_rhotf, eigvecs_rhotf = rho_tf.eigenstates()
    eigvals_rhotf, eigvecs_rhotf = rho_tf.eigenstates()
    eigvals_rhotf = np.clip(np.real(eigvals_rhotf), 0.0, None)


    # =====================================================
    # Step 3 — Construct thermal reference state
    # (used only for stochastic athermality)
    # =====================================================
    
    Z_initial = np.sum(np.exp(-beta * eigvals_H0))
    Z_final   = np.sum(np.exp(-beta * eigvals_Hf))

    rho_initial_th = (-beta * H_initial).expm() / Z_initial
    rho_final_th   = (-beta * H_final).expm() / Z_final


    DeltaF = (-1/beta) * np.log(Z_final / Z_initial)


    # =====================================================
    # Step 4 — Construct dephased initial and final state
    #
    # This corresponds to removing coherence in the
    # eigenbasis of H_initial:
    #
    #     rho_initial_diag = sum_m Π_m rho Π_m
    #
    # where Π_m are the initial energy projectors, and
    # similarly for the final state:
    #
    #     rho_final_diag = sum_n Π_n rho Π_n
    #
    # where Π_n are the final energy projectors.
    # =====================================================

    dim = len(eigvals_H0)

    rho_initial_diag = 0
    rho_final_diag   = 0


    for m in range(dim):

        projector_0 = eigvecs_H0[m] * eigvecs_H0[m].dag()

        rho_initial_diag += (

            projector_0
            *
            (eigvecs_H0[m].dag() @ rho_initial @ eigvecs_H0[m])

        )


    for n in range(dim):

        projector_f = eigvecs_Hf[n] * eigvecs_Hf[n].dag()

        rho_final_diag += (

            projector_f
            *
            (eigvecs_Hf[n].dag() @ rho_tf @ eigvecs_Hf[n])

        )


    # =====================================================
    # Step 5 — Allocate trajectory tensors
    # =====================================================

    P_gamma = np.zeros((dim, dim, dim, dim))
    
    P_gamma_bwd = np.zeros((dim, dim, dim, dim))

    W_gamma = np.zeros((dim, dim, dim, dim))

    W_gamma_bwd = np.zeros((dim, dim, dim, dim))

    C_gamma = np.zeros((dim, dim, dim, dim))

    C_gamma_bwd = np.zeros((dim, dim, dim, dim))

    A_gamma = np.zeros((dim, dim, dim, dim))

    A_gamma_bwd = np.zeros((dim, dim, dim, dim))


    # =====================================================
    # Step 6 — Compute stochastic work values
    #
    # Work is defined trajectory-wise as:
    #
    #     W_nm = E_n^f − E_m^0
    #
    # independent of coherence indices (i,j)
    # =====================================================

    for i in range(dim):
        for m in range(dim):
            for j in range(dim):
                for n in range(dim):

                    W_gamma[i,m,j,n] = (
                        eigvals_Hf[n] - eigvals_H0[m]
                    )

                    W_gamma_bwd[i,m,j,n] = (
                        eigvals_H0[m] - eigvals_Hf[n]
                    )


    # =====================================================
    # Step 7 — Compute trajectory probability P(gamma)
    #
    # Bayesian trajectory decomposition:
    #
    # P(gamma) = p(i) p(m|i) p(j|i) p(n|j)
    #
    # explicitly:
    #
    # p(i)      = eigenvalue of rho_initial
    #
    # p(m|i)    = | <E_m^0 | i> |^2
    #
    # p(j|i)    = | <j | U | i> |^2
    #
    # p(n|j)    = | <E_n^f | j> |^2
    #
    # therefore:
    #
    # P(i,m,j,n)
    #
    # = eigvals_rho0[i]
    #
    #   × |<E_m^0 | i>|²
    #
    #   × |<j | U | i>|²
    #
    #   × |<E_n^f | j>|²
    #
    # Each factor corresponds to one physical step:
    #
    # (1) sampling eigenstate of rho_initial
    # (2) projecting into energy basis of H_initial
    # (3) unitary transition
    # (4) projection into energy basis of H_final
    #
    # This structure ensures normalization:
    #
    # sum_gamma P(gamma) = 1
    # =====================================================

    for i in range(dim):

        p_i = eigvals_rho0[i]

        for m in range(dim):

            # -----------------------------------------
            # overlap_initial
            #
            # probability of observing energy eigenstate
            # |E_m^0> conditioned on initial eigenstate |i>
            #
            # p(m|i) = | <E_m^0 | i> |^2
            # -----------------------------------------

            overlap_initial = abs(

                eigvecs_H0[m].dag()
                @
                eigvecs_rho0[i]

            )**2


            for j in range(dim):

                # -----------------------------------------
                # transition probability
                #
                # probability of transition:
                #
                # |i> → |j>
                #
                # under unitary evolution
                #
                # p(j|i) = | <j | U | i> |^2
                # -----------------------------------------

                p_j = eigvals_rhotf[i]  # note: i and j are swapped in the backward protocol

                transition_fwd = abs(

                    eigvecs_rhotf[j].dag()
                    @
                    U
                    @
                    eigvecs_rho0[i]

                )**2

                transition_bwd = abs(

                    eigvecs_rho0[i].dag()
                    @
                    U.dag()
                    @
                    eigvecs_rhotf[j]

                )**2

                for n in range(dim):

                    # -----------------------------------------
                    # overlap_final
                    #
                    # probability of observing final energy
                    # eigenstate |E_n^f> conditioned on |j>
                    #
                    # p(n|j) = | <E_n^f | j> |^2
                    # -----------------------------------------

                    overlap_final = abs(

                        eigvecs_Hf[n].dag()
                        @
                        eigvecs_rhotf[j]

                    )**2


                    P_gamma[i, m, j, n] = (

                        p_i
                        *
                        overlap_initial
                        *
                        transition_fwd
                        *
                        overlap_final

                    )

                    P_gamma_bwd[i, m, j, n] = (

                        p_j
                        *
                        overlap_final
                        *
                        transition_bwd
                        *
                        overlap_initial

                    )


    with np.errstate(divide="ignore", invalid="ignore"):
    # =====================================================
    # Step 8 — Compute stochastic coherence contribution
    #
    # This quantity measures the trajectory-level change
    # in quantum coherence between:
    #
    #     initial eigenbasis of rho_initial
    # and
    #     energy eigenbasis of H_initial
    #
    # together with the analogous contribution at the final
    # time between:
    #
    #     eigenbasis of rho_tf
    # and
    #     energy eigenbasis of H_final
    #
    # Therefore this is NOT simply an initial-state quantity.
    # It is a trajectory-resolved difference:
    #
    #     C_gamma = C_final − C_initial
    #
    # where
    #
    #     C_initial = log( p_i / p_diag_initial(m) )
    #
    #     C_final   = log( p_j / p_diag_final(n) )
    #
    # Explicitly:
    #
    #     C_gamma =
    #
    #     log( eigvals_rhotf[j] / p_diag_final(n) )
    #     −
    #     log( eigvals_rho0[i] / p_diag_initial(m) )
    #
    # Interpretation:
    #
    # Measures how much basis-mismatch (coherence resource)
    # is gained or lost along trajectory gamma = (i,m,j,n)
    #
    # If eigenbases coincide:
    #
    #     rho ↔ H
    #
    # then:
    #
    #     C_gamma = 0
    #
    # and no coherence contribution appears in the DFT.
    # =====================================================
        for i in range(dim):

            for m in range(dim):

                # ---------------------------------------------
                # Population of energy eigenstate |E_m^0>
                # after removing coherence from rho_initial
                #
                # This corresponds to:
                #
                # p_diag_initial(m) =
                #
                # <E_m^0 | rho_initial_diag | E_m^0>
                #
                # i.e. classical population associated with
                # energy eigenstate m after dephasing.
                # ---------------------------------------------

                p_diag_initial = np.real(

                    eigvecs_H0[m].dag()
                    @ rho_initial_diag
                    @ eigvecs_H0[m]

                )


                for j in range(dim):

                    for n in range(dim):

                        # ---------------------------------------------
                        # Population of energy eigenstate |E_n^f>
                        # after removing coherence from rho_tf
                        #
                        # This defines:
                        #
                        # p_diag_final(n) =
                        #
                        # <E_n^f | rho_final_diag | E_n^f>
                        #
                        # representing classical occupation probability
                        # of level n after final dephasing.
                        # ---------------------------------------------

                        p_diag_final = np.real(

                            eigvecs_Hf[n].dag()
                            @ rho_final_diag
                            @ eigvecs_Hf[n]

                        )

                        # ---------------------------------------------
                        # Trajectory-level stochastic coherence difference
                        # C_gamma = C_final − C_initial
                        # where
                        # C_initial = log( p_i / p_diag_initial(m) )
                        # C_final   = log( p_j / p_diag_final(n) )
                        # ---------------------------------------------

                        C_gamma[i, m, j, n] = (

                            np.log(

                                eigvals_rhotf[j]
                                /
                                p_diag_final

                            )

                            -

                            np.log(

                                eigvals_rho0[i]
                                /
                                p_diag_initial

                            )

                        )

                        C_gamma_bwd[i, m, j, n] = (

                            np.log(

                                eigvals_rho0[i]
                                /
                                p_diag_initial

                            )

                            -

                            np.log(

                                eigvals_rhotf[j]
                                /
                                p_diag_final

                            
                            )
                        )
    # =====================================================
    # Step 9 — Compute stochastic athermality contribution
    #
    # This quantity measures deviation from thermal
    # equilibrium along each trajectory.
    #
    # More precisely:
    #
    # it compares diagonal populations of the system
    # with respect to the corresponding Gibbs state
    # populations at initial and final times.
    #
    # Therefore:
    #
    #     A_gamma = A_final − A_initial
    #
    # where
    #
    #     A_initial =
    #
    #     log( p_diag_initial(m) / p_th_initial(m) )
    #
    # and
    #
    #     A_final =
    #
    #     log( p_diag_final(n) / p_th_final(n) )
    #
    # Explicitly:
    #
    #     A_gamma =
    #
    #     log( p_diag_final(n) / p_th_final(n) )
    #     −
    #     log( p_diag_initial(m) / p_th_initial(m) )
    #
    # =====================================================

        for i in range(dim):

            for m in range(dim):

                p_diag_initial = np.real(
                    eigvecs_H0[m].dag()
                    @ rho_initial_diag
                    @ eigvecs_H0[m]
                )

                # ---------------------------------------------
                # Thermal population of level m at initial time
                #
                # p_th_initial(m) =
                #
                # <E_m^0 | rho_initial_th | E_m^0>
                # ---------------------------------------------

                p_th_initial = np.real(

                    eigvecs_H0[m].dag()
                    @ rho_initial_th
                    @ eigvecs_H0[m]

                )

                for j in range(dim):

                    for n in range(dim):

                        p_diag_final = np.real(
                            eigvecs_Hf[n].dag()
                            @ rho_final_diag
                            @ eigvecs_Hf[n]
                        )

                        # ---------------------------------------------
                        # Thermal population of level n at final time
                        #
                        # p_th_final(n) =
                        #
                        # <E_n^f | rho_final_th | E_n^f>
                        # ---------------------------------------------

                        p_th_final = np.real(

                            eigvecs_Hf[n].dag()
                            @ rho_final_th
                            @ eigvecs_Hf[n]

                        )


                        A_gamma[i,m,j,n] = (

                            np.log(

                                p_diag_final
                                /
                                p_th_final

                            )

                            -

                            np.log(

                                p_diag_initial
                                /
                                p_th_initial

                            )

                        )

                        
                        A_gamma_bwd[i,m,j,n] = (

                            np.log(

                                p_diag_initial
                                /
                                p_th_initial

                            )

                            -

                            np.log(
                                p_diag_final
                                /
                                p_th_final

                            )

                        )

    

    p_diag_0_arr = np.array([np.real(eigvecs_H0[m].dag() @ rho_initial_diag @ eigvecs_H0[m]) for m in range(dim)])
    p_diag_f_arr = np.array([np.real(eigvecs_Hf[n].dag() @ rho_final_diag @ eigvecs_Hf[n]) for n in range(dim)])
    p_th_0_arr   = np.array([np.real(eigvecs_H0[m].dag() @ rho_initial_th @ eigvecs_H0[m]) for m in range(dim)])
    p_th_f_arr   = np.array([np.real(eigvecs_Hf[n].dag() @ rho_final_th @ eigvecs_Hf[n]) for n in range(dim)])

    if np.any(p_diag_0_arr < 1e-3):
        print("tiny p_diag_initial:", p_diag_0_arr)
    if np.any(p_diag_f_arr < 1e-3):
        print("tiny p_diag_final:", p_diag_f_arr)
    if np.any(eigvals_rho0 < 1e-3):
        print("tiny eigvals_rho0:", eigvals_rho0)
    if np.any(eigvals_rhotf < 1e-3):
        print("tiny eigvals_rhotf:", eigvals_rhotf)
    if np.any(p_th_0_arr < 1e-3):
        print("tiny p_th_initial:", p_th_0_arr)
    if np.any(p_th_f_arr < 1e-3):
        print("tiny p_th_final:", p_th_f_arr)
  
  
    # =====================================================
    # Step 10 — Build trajectory dataframe
    #
    # Each row corresponds to one trajectory:
    #
    # gamma = (i,m,j,n)
    #
    # storing:
    #
    # p_gamma  : trajectory probability
    # W        : stochastic work
    # C        : stochastic coherence contribution
    # A        : stochastic athermality contribution
    # Deltaf   : trajectory-level effective free energy
    #
    # where:
    #
    # Deltaf_gamma =
    #
    # DeltaF + (1/beta)*(C_gamma + A_gamma)
    #
    # This quantity is the non-equilibrium free energy difference along
    # trajectory gamma, and appears explicitly in the trajectory-level
    # fluctuation relations with coherence.
    # =====================================================

    rows = []

    for i in range(dim):

        for m in range(dim):

            for j in range(dim):

                for n in range(dim):

                    rows.append({

                        "i": i,
                        "m": m,
                        "j": j,
                        "n": n,

                        "p_gamma": P_gamma[i, m, j, n],

                        "p_gamma_bwd": P_gamma_bwd[i, m, j, n],

                        "W": W_gamma[i,m,j,n],

                        "W_bwd": W_gamma_bwd[i,m,j,n],

                        "C": C_gamma[i, m, j, n],

                        "C_bwd": C_gamma_bwd[i, m, j, n],

                        "A": A_gamma[i,m,j,n],

                        "A_bwd": A_gamma_bwd[i,m,j,n],

                        "Deltaf": DeltaF + (1/beta)*(C_gamma[i,m,j,n] + A_gamma[i,m,j,n])

                    })

    df_traj = pd.DataFrame(rows)


    # =====================================================
    # Step 11 — Construct marginal distributions
    #
    # These are obtained by summing trajectory probabilities
    # over all compatible trajectories producing identical:
    #
    # W   → stochastic work distribution
    #
    # C   → stochastic coherence distribution
    #
    # A   → stochastic athermality distribution
    #
    # Example:
    #
    # P(W) = Σ_gamma P(gamma) δ(W − W_gamma)
    #
    # implemented numerically using groupby().
    #
    # =====================================================

    df_work       = _group_marginal(df_traj, "W", "p_gamma")
    df_coh        = _group_marginal(df_traj, "C", "p_gamma")
    df_atherm     = _group_marginal(df_traj, "A", "p_gamma")
    df_work_bwd   = _group_marginal(df_traj, "W_bwd", "p_gamma_bwd")
    df_coh_bwd    = _group_marginal(df_traj, "C_bwd", "p_gamma_bwd")
    df_atherm_bwd = _group_marginal(df_traj, "A_bwd", "p_gamma_bwd")

    # =====================================================
    # Step 12 — return structured output dictionary
    #
    # Returned objects include:
    #
    # P_gamma  : full trajectory probability tensor
    #
    # W_gamma  : stochastic work matrix
    #
    # C_gamma  : stochastic coherence tensor
    #
    # A_gamma  : stochastic athermality matrix
    #
    # df_traj  : trajectory-level dataframe
    #
    # df_work  : marginal work distribution
    #
    # df_coh   : marginal coherence distribution
    #
    # df_atherm: marginal athermality distribution
    #
    # =====================================================

    return {

        "P_gamma": P_gamma,

        "P_gamma_bwd": P_gamma_bwd,

        "W_gamma": W_gamma,

        "C_gamma": C_gamma,

        "A_gamma": A_gamma,

        "df_traj": df_traj,

        "df_work": df_work,

        "df_coh": df_coh,

        "df_atherm": df_atherm,

        "df_work_bwd": df_work_bwd,

        "df_coh_bwd": df_coh_bwd,

        "df_atherm_bwd": df_atherm_bwd,

        "DeltaF": DeltaF

    }

def verify_closed_dft(
    result,
    beta,
    epsilon=1e-12,
    print_diagnostics=True
):
    """
    Robust trajectory-level verification of the Detailed Fluctuation Theorem:

        P_F(gamma) / P_B(gamma*) = exp[ beta ( W_gamma - Deltaf_gamma ) ]

    where:

        gamma  = (i,m,j,n)
        gamma* = (j,n,i,m)

    Uses trajectory-level probability tables from Bayes trajectory construction.

    Parameters
    ----------
    result_forward : dict
        Output of bayes_trajectory_distribution(...)

    result_backward : dict
        Output of bayes_trajectory_distribution(...)

    beta : float
        Inverse temperature

    epsilon : float
        Numerical tolerance separating physical zeros from rounding noise

    print_diagnostics : bool
        If True prints discarded trajectory diagnostics
    """

    df_fwd = result["df_traj"]

    DeltaF = result["DeltaF"]

    lhs_vals = []
    rhs_vals = []
    W_vals   = []
    Deltaf_vals = []

    discarded = []

    pf_W = {}    

    # --------------------------------------------------
    # Loop over forward trajectories
    # --------------------------------------------------

    for _, row in df_fwd.iterrows():

        i = int(row["i"])
        m = int(row["m"])
        j = int(row["j"])
        n = int(row["n"])

        pf = row["p_gamma"]
        pb = row["p_gamma_bwd"]
        W  = row["W"]
        Deltaf = row["Deltaf"]
        
        # --------------------------------------------------
        # Support mask logic
        # --------------------------------------------------

        if pf <= epsilon or pb <= epsilon:

            discarded.append(
                ((i,m,j,n), "Outside common support")
            )

            continue


        # --------------------------------------------------
        # Compute log-ratio and theoretical prediction
        # --------------------------------------------------

        lhs = np.log(pf) - np.log(pb)
        rhs = beta * (W - Deltaf)

        print((i,m,j,n), 'lhs-rhs:', lhs-rhs, 'pf:', pf, 'pb:', pb, 'W:', W, 'Deltaf:', Deltaf)

        lhs_vals.append(lhs)
        rhs_vals.append(rhs)
        W_vals.append(W)
        Deltaf_vals.append(Deltaf)

    # --------------------------------------------------
    # Convert lists to arrays
    # --------------------------------------------------

    lhs_vals = np.array(lhs_vals)
    rhs_vals = np.array(rhs_vals)
    W_vals   = np.array(W_vals)
    Deltaf_vals = np.array(Deltaf_vals)

    # --------------------------------------------------
    # Compute distance to theoretical plane
    #
    # Plane equation:
    #
    # z = beta (W − Deltaf)
    #
    # distance = z_num − z_theory
    # --------------------------------------------------

    plane_vals = beta * (W_vals - Deltaf_vals)

    distance = lhs_vals - plane_vals

    print("\nPlane-distance diagnostics:")

    print("Max distance =", np.max(np.abs(distance)))
    print("Mean distance =", np.mean(np.abs(distance)))

    # --------------------------------------------------
    # Build theoretical plane mesh
    # --------------------------------------------------

    W_range = np.linspace(min(W_vals), max(W_vals), 25)

    Deltaf_range = np.linspace(min(Deltaf_vals), max(Deltaf_vals), 25)

    W_grid, Deltaf_grid = np.meshgrid(
        W_range,
        Deltaf_range
    )

    Z_plane = beta * (W_grid - Deltaf_grid)

    # --------------------------------------------------
    # 3D visualization
    # --------------------------------------------------

    fig = plt.figure(figsize=(9,7))

    ax = fig.add_subplot(111, projection="3d")

    # Scatter points

    ax.scatter(
        W_vals,
        Deltaf_vals,
        lhs_vals,
        s=60
    )


    # Draw distance-to-plane segments

    for w, df, lhs, rhs in zip(
        W_vals,
        Deltaf_vals,
        lhs_vals,
        rhs_vals
    ):

        ax.plot(
            [w, w],
            [df, df],
            [lhs, rhs],
            linewidth=1
        )


    # Plot theoretical plane

    ax.plot_surface(
        W_grid,
        Deltaf_grid,
        Z_plane,
        alpha=0.25
    )

    # Labels

    ax.set_xlabel("Work W_gamma")

    ax.set_ylabel("Delta f_gamma")

    ax.set_zlabel("log(P_F / P_B)")


    ax.set_title(

        "Trajectory-level Detailed Fluctuation Theorem verification"

    )

    plt.show()

    # --------------------------------------------------
    # Diagnostics
    # --------------------------------------------------

    if print_diagnostics:

        print("\nDiscarded trajectories:")

    for entry in discarded:

        print(
            f"gamma = {entry[0]} → {entry[1]}"
        )

    
    return {

        "lhs_vals": lhs_vals,
        "rhs_vals": rhs_vals,
        "W_vals": W_vals,
        "Deltaf_vals": Deltaf_vals,
        "DeltaF": DeltaF,
        "discarded": discarded,
        "pf_W": pf_W

    }

def verify_ift(df_traj, beta, plot=True, epsilon=1e-12):
    """
    Verify the Integral Fluctuation Theorem (IFT):

        < exp( -beta ( W - Deltaf ) ) > = 1

    where Deltaf is the trajectory-level nonequilibrium
    free energy difference.

    Parameters
    ----------
    df_traj : pandas.DataFrame
        DataFrame containing trajectory-level quantities
        with columns:

            p_gamma
            W
            Deltaf

    beta : float
        inverse temperature

    plot : bool
        if True produces verification plots


    Returns
    -------
    dict containing:

        IFT_value
        relative_error
        trajectory_weights
    """

    # -------------------------------------------------
    # Step 1 — extract trajectory quantities
    # -------------------------------------------------

    active  = df_traj[df_traj["p_gamma"] > epsilon]
    pf      = active["p_gamma"].values
    W       = active["W"].values
    Deltaf  = active["Deltaf"].values


    # -------------------------------------------------
    # Step 2 — compute exponential trajectory observable
    #
    # Each trajectory contributes:
    #
    # exp( -beta (W - Deltaf) )
    # -------------------------------------------------

    exp_values = np.exp(-beta * (W - Deltaf))


    # -------------------------------------------------
    # Step 3 — compute ensemble average
    #
    # < exp(...) > = sum_gamma P(gamma) exp(...)
    # -------------------------------------------------

    IFT_value = np.sum(pf * exp_values)


    # -------------------------------------------------
    # Step 4 — compute relative error
    # -------------------------------------------------

    relative_error = np.abs(IFT_value - 1)


    print("IFT verification:")
    print(f"<exp(-beta(W-Deltaf))> = {IFT_value:.10f}")
    print(f"Relative error        = {relative_error:.3e}")


    # -------------------------------------------------
    # Step 5 — optional plots
    # -------------------------------------------------

    if plot:

        # =============================================
        # Plot 1 — trajectory contributions
        # =============================================

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.scatter(range(len(exp_values)), exp_values, s=45, zorder=3)
        ax.axhline(y=1.0, linestyle="--", color="tab:red", lw=1.5, zorder=2, label="Exact = 1")

        # Disable scientific offset (e.g., 1e-11+9.999999999e-1)
        ax.ticklabel_format(useOffset=False, axis="y")

        # If all points are numerically equal to 1, use a clean fixed window around 1.0
        max_dev = np.max(np.abs(exp_values - 1.0))
        if max_dev < 1e-3:
            ax.set_ylim(0.8, 1.2)
        else:
            margin = 0.1 * (np.max(exp_values) - np.min(exp_values))
            ax.set_ylim(np.min(exp_values) - margin, np.max(exp_values) + margin)

        ax.set_title(r"Trajectory contributions: $e^{-\beta(W - \Delta f_{\mathrm{neq}})}$")
        ax.set_xlabel("Trajectory index")
        ax.set_ylabel(r"$e^{-\beta(W - \Delta f_{\mathrm{neq}})}$")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        
    return {

        "IFT_value": IFT_value,

        "relative_error": relative_error,

        "trajectory_exp_values": exp_values

    }

def verify_dft(
    result_forward,
    result_backward,
    beta,
    epsilon=1e-12,
    print_diagnostics=True
):
    """
    Robust trajectory-level verification of the Detailed Fluctuation Theorem:

        P_F(gamma) / P_B(gamma*) = exp[ beta ( W_gamma - Deltaf_gamma ) ]

    where:

        gamma  = (i,m,j,n)
        gamma* = (j,n,i,m)

    Uses trajectory-level probability tables from Bayes trajectory construction.

    Parameters
    ----------
    result_forward : dict
        Output of bayes_trajectory_distribution(...)

    result_backward : dict
        Output of bayes_trajectory_distribution(...)

    beta : float
        Inverse temperature

    epsilon : float
        Numerical tolerance separating physical zeros from rounding noise

    print_diagnostics : bool
        If True prints discarded trajectory diagnostics
    """

    import numpy as np
    import matplotlib.pyplot as plt

    df_fwd = result_forward["df_traj"]
    df_bwd = result_backward["df_traj"]

    DeltaF = result_forward["DeltaF"]

    lhs_vals = []
    rhs_vals = []
    W_vals   = []
    Deltaf_vals = []

    discarded = []

    pf_W = {}
    pb_minus_W = {}
    

    # --------------------------------------------------
    # Loop over forward trajectories
    # --------------------------------------------------

    for _, row in df_fwd.iterrows():

        i = int(row["i"])
        m = int(row["m"])
        j = int(row["j"])
        n = int(row["n"])

        pf = row["p_gamma"]
        W  = row["W"]
        Deltaf = row["Deltaf"]

        # --------------------------------------------------
        # Find reversed trajectory gamma*
        # gamma* = (j,n,i,m)
        # --------------------------------------------------

        match = df_bwd[
            (df_bwd["i"] == j)
            &
            (df_bwd["m"] == n)
            &
            (df_bwd["j"] == i)
            &
            (df_bwd["n"] == m)
        ]

        if len(match) != 1:
            discarded.append(
                ((i,m,j,n), "No backward counterpart")
            )

            continue

        pb = match.iloc[0]["p_gamma"]

        pf_W[W] = pf_W.get(W, 0.0) + pf
        pb_minus_W[W] = pb_minus_W.get(W, 0.0) + pb
        
        # --------------------------------------------------
        # Support mask logic
        # --------------------------------------------------

        if pf <= epsilon or pb <= epsilon:

            discarded.append(
                ((i,m,j,n), "Outside common support")
            )

            continue


        # --------------------------------------------------
        # Compute log-ratio and theoretical prediction
        # --------------------------------------------------

        lhs = np.log(pf) - np.log(pb)
        rhs = beta * (W - Deltaf)

        print((i,m,j,n), 'lhs-rhs:', lhs-rhs, 'pf:', pf, 'pb:', pb, 'W:', W, 'Deltaf:', Deltaf)



        lhs_vals.append(lhs)
        rhs_vals.append(rhs)
        W_vals.append(W)
        Deltaf_vals.append(Deltaf)



    # --------------------------------------------------
    # Convert lists to arrays
    # --------------------------------------------------

    lhs_vals = np.array(lhs_vals)
    rhs_vals = np.array(rhs_vals)
    W_vals   = np.array(W_vals)
    Deltaf_vals = np.array(Deltaf_vals)

    # --------------------------------------------------
    # Compute distance to theoretical plane
    #
    # Plane equation:
    #
    # z = beta (W − Deltaf)
    #
    # distance = z_num − z_theory
    # --------------------------------------------------

    plane_vals = beta * (W_vals - Deltaf_vals)

    distance = lhs_vals - plane_vals


    print("\nPlane-distance diagnostics:")

    print("Max distance =", np.max(np.abs(distance)))
    print("Mean distance =", np.mean(np.abs(distance)))


    # --------------------------------------------------
    # Build theoretical plane mesh
    # --------------------------------------------------

    W_range = np.linspace(min(W_vals), max(W_vals), 25)

    Deltaf_range = np.linspace(min(Deltaf_vals), max(Deltaf_vals), 25)

    W_grid, Deltaf_grid = np.meshgrid(
        W_range,
        Deltaf_range
    )

    Z_plane = beta * (W_grid - Deltaf_grid)

    if np.std(Deltaf_vals) < 1e-10:

        print("Δf trajectory-independent → switching to Crooks plot")

    else:

        # --------------------------------------------------
        # 3D visualization
        # --------------------------------------------------

        fig = plt.figure(figsize=(9,7))

        ax = fig.add_subplot(111, projection="3d")

        # Scatter points

        ax.scatter(
            W_vals,
            Deltaf_vals,
            lhs_vals,
            s=60
        )


        # Draw distance-to-plane segments

        for w, df, lhs, rhs in zip(
            W_vals,
            Deltaf_vals,
            lhs_vals,
            rhs_vals
        ):

            ax.plot(
                [w, w],
                [df, df],
                [lhs, rhs],
                linewidth=1
            )


        # Plot theoretical plane

        ax.plot_surface(
            W_grid,
            Deltaf_grid,
            Z_plane,
            alpha=0.25
        )

        # Labels

        ax.set_xlabel("Work W_gamma")

        ax.set_ylabel("Delta f_gamma")

        ax.set_zlabel("log(P_F / P_B)")


        ax.set_title(

            "Trajectory-level Detailed Fluctuation Theorem verification"

        )

        plt.show()

    # --------------------------------------------------
    # Diagnostics
    # --------------------------------------------------

    if print_diagnostics:

        print("\nDiscarded trajectories:")

        for entry in discarded:

            print(
                f"gamma = {entry[0]} → {entry[1]}"
            )

    common_W = sorted(set(pf_W.keys()) & set(pb_minus_W.keys()))

    W_marginal_vals = np.array(common_W)

    pf_vals = np.array([pf_W[w] for w in common_W])
    pb_vals = np.array([pb_minus_W[w] for w in common_W])

    log_ratio = np.log(pf_vals) - np.log(pb_vals)

    crooks_rhs = beta * (W_marginal_vals - DeltaF)

    plt.figure(figsize=(7,5))

    plt.scatter(
        W_marginal_vals,
        log_ratio,
        label="Numerical"
    )

    plt.plot(
        W_marginal_vals,
        crooks_rhs,
        linestyle="--",
        label="Crooks prediction"
    )

    plt.xlabel("Work W")

    plt.ylabel("log(P_F(W)/P_B(-W))")

    plt.title("Crooks Fluctuation Theorem verification")

    plt.legend()

    plt.grid(True)

    plt.show()

    return {

        "lhs_vals": lhs_vals,
        "rhs_vals": rhs_vals,
        "W_vals": W_vals,
        "Deltaf_vals": Deltaf_vals,
        "DeltaF": DeltaF,
        "discarded": discarded,
        "pf_W": pf_W,
        "pb_minus_W": pb_minus_W

    }

def bayes_trajectory_open_system(
    H_S_initial,
    H_S_final,
    H_R,
    U_SR,
    rho_S_initial,
    beta
):
    """
    Compute trajectory probability distribution P(gamma) for an OPEN quantum system,
    where gamma = (i, m, mu, j, n, nu).
    
    H_R is the reservoir Hamiltonian.
    U_SR is the global unitary acting on System (tensor) Reservoir.
    """

    # =====================================================
    # Step 1 — Diagonalize operators
    # =====================================================
    eigvals_rho0, eigvecs_rho0 = rho_S_initial.eigenstates()
    eigvals_rho0 = np.clip(np.real(eigvals_rho0), 0.0, None)
    eigvals_H0, eigvecs_H0 = H_S_initial.eigenstates()
    eigvals_Hf, eigvecs_Hf = H_S_final.eigenstates()
    eigvals_HR, eigvecs_HR = H_R.eigenstates()

    dimS = len(eigvals_H0)
    dimR = len(eigvals_HR)

    # =====================================================
    # Step 2 — Construct thermal reservoir & Global initial state
    # =====================================================
    Z_R = np.sum(np.exp(-beta * eigvals_HR))
    rho_R_initial = (-beta * H_R).expm() / Z_R
    eigvals_rhoR = np.exp(-beta * eigvals_HR) / Z_R # Thermal populations
    
    rho_SR_initial = qt.tensor(rho_S_initial, rho_R_initial)

    # =====================================================
    # Step 3 — Compute dynamically evolved states via U_SR
    # =====================================================
    rho_SR_tf = U_SR * rho_SR_initial * U_SR.dag()
    
    # Keep all subsystems belonging to S (works for single or multi-partite S and R)
    sys_indices = list(range(len(rho_S_initial.dims[0])))
    rho_S_tf = rho_SR_tf.ptrace(sys_indices)
    eigvals_rhotf, eigvecs_rhotf = rho_S_tf.eigenstates()
    eigvals_rhotf = np.clip(np.real(eigvals_rhotf), 0.0, None)

    # =====================================================
    # Step 4 — System Thermal Reference States & Free Energy
    # =====================================================
    Z_initial = np.sum(np.exp(-beta * eigvals_H0))
    Z_final   = np.sum(np.exp(-beta * eigvals_Hf))

    rho_initial_th = (-beta * H_S_initial).expm() / Z_initial
    rho_final_th   = (-beta * H_S_final).expm() / Z_final

    DeltaF = (-1/beta) * np.log(Z_final / Z_initial)

    # =====================================================
    # Step 5 — Construct dephased system states
    # Note: using qt.expect avoids Qobj dimensionality issues
    # =====================================================
    rho_initial_diag = 0
    rho_final_diag   = 0

    for m in range(dimS):
        proj_0 = eigvecs_H0[m] * eigvecs_H0[m].dag()
        rho_initial_diag += proj_0 * qt.expect(rho_S_initial, eigvecs_H0[m])

    for n in range(dimS):
        proj_f = eigvecs_Hf[n] * eigvecs_Hf[n].dag()
        rho_final_diag += proj_f * qt.expect(rho_S_tf, eigvecs_Hf[n])

    # =====================================================
    # Step 6 — Pre-allocate global tensor states to speed up loops
    # states_i_mu = |i> (x) |mu>
    # states_j_nu = |j> (x) |nu>
    # =====================================================
    states_i_mu = [[qt.tensor(eigvecs_rho0[i], eigvecs_HR[mu]) for mu in range(dimR)] for i in range(dimS)]
    states_j_nu = [[qt.tensor(eigvecs_rhotf[j], eigvecs_HR[nu]) for nu in range(dimR)] for j in range(dimS)]

    rows = []

    # =====================================================
    # Step 7 — 6D Loop over Trajectories gamma = (i, m, mu, j, n, nu)
    # =====================================================
    for i in range(dimS):
        p_i = eigvals_rho0[i]
        
        for m in range(dimS):
            # Using .overlap() and expect() for absolute safety
            overlap_initial = np.abs(eigvecs_H0[m].overlap(eigvecs_rho0[i]))**2
            
            p_diag_initial = qt.expect(rho_initial_diag, eigvecs_H0[m])
            p_th_initial   = qt.expect(rho_initial_th, eigvecs_H0[m])
            
            for mu in range(dimR):
                p_mu = eigvals_rhoR[mu]
                
                for j in range(dimS):
                    p_j = eigvals_rhotf[j]
                    
                    for n in range(dimS):
                        overlap_final = np.abs(eigvecs_Hf[n].overlap(eigvecs_rhotf[j]))**2
                        
                        p_diag_final = qt.expect(rho_final_diag, eigvecs_Hf[n])
                        p_th_final   = qt.expect(rho_final_th, eigvecs_Hf[n])
                        
                        for nu in range(dimR):
                            p_nu = eigvals_rhoR[nu]
                            
                            # Transition probability under global unitary
                            transition_fwd = np.abs(states_j_nu[j][nu].overlap(U_SR * states_i_mu[i][mu]))**2
                            transition_bwd = np.abs(states_i_mu[i][mu].overlap(U_SR.dag() * states_j_nu[j][nu]))**2

                            # Probabilities P(gamma) and P(gamma*)
                            P_gamma = p_i * p_mu * overlap_initial * transition_fwd * overlap_final
                            P_gamma_bwd = p_j * p_nu * overlap_final * transition_bwd * overlap_initial

                            # Stochastic Work w = Delta u_S + Delta u_R
                            W = (eigvals_Hf[n] - eigvals_H0[m]) + (eigvals_HR[nu] - eigvals_HR[mu])
                            W_bwd = (eigvals_H0[m] - eigvals_Hf[n]) + (eigvals_HR[mu] - eigvals_HR[nu])

                            # Coherence & Athermality (System properties only)
                            with np.errstate(divide="ignore", invalid="ignore"):
                                C_gamma = np.log(p_j / p_diag_final) - np.log(p_i / p_diag_initial)
                                A_gamma = np.log(p_diag_final / p_th_final) - np.log(p_diag_initial / p_th_initial)

                            # Record trajectory
                            rows.append({
                                "i": i, "m": m, "mu": mu,
                                "j": j, "n": n, "nu": nu,
                                "p_gamma": P_gamma,
                                "p_gamma_bwd": P_gamma_bwd,
                                "W": W,
                                "W_bwd": W_bwd,
                                "C": C_gamma,
                                "A": A_gamma,
                                "Deltaf": DeltaF + (1/beta)*(C_gamma + A_gamma)
                            })

    df_traj = pd.DataFrame(rows)

    # Marginal distributions (groupby work, coherence, athermality)
    df_work   = _group_marginal(df_traj, "W", "p_gamma")
    df_coh    = _group_marginal(df_traj, "C", "p_gamma")
    df_atherm = _group_marginal(df_traj, "A", "p_gamma")
    df_Deltaf = _group_marginal(df_traj, "Deltaf", "p_gamma")
    
    return {
        "df_traj": df_traj,
        "df_work": df_work,
        "DeltaF": DeltaF,
        "df_coh": df_coh,
        "df_atherm": df_atherm,
        "df_Deltaf": df_Deltaf
    }

def verify_open_ift(result, beta, epsilon=1e-12):
    """
    Verifies the Integral Fluctuation Theorem (IFT) and the Generalized Second Law 
    for open quantum systems.
    
    IFT: < exp[-beta * (W - Delta f_gamma)] > = 1
    2nd Law: < W > >= < Delta f_gamma >
    """
    df_traj = result["df_traj"]
    active  = df_traj[df_traj["p_gamma"] > epsilon]
    DeltaF_eq = result["DeltaF"]
    
    # Extract arrays for fast numpy computation
    p_gamma = active["p_gamma"].values
    W       = active["W"].values
    Deltaf  = active["Deltaf"].values
    C       = active["C"].values
    A       = active["A"].values
    
    # =====================================================
    # 1. Evaluate the IFT
    # Exponent: -beta * (W - Deltaf)
    # =====================================================
    exp_factors = np.exp(-beta * (W - Deltaf))
    ift_value = np.sum(p_gamma * exp_factors)
    
    # =====================================================
    # 2. Evaluate the Generalized Second Law (Averages)
    # =====================================================
    avg_W = np.sum(p_gamma * W)
    avg_Deltaf = np.sum(p_gamma * Deltaf)
    
    avg_C = np.sum(p_gamma * C)
    avg_A = np.sum(p_gamma * A)
    
    # =====================================================
    # Diagnostics & Output
    # =====================================================
    print("=== Open System IFT Verification ===")
    print(f"IFT Value <exp[-beta(W - Delta f_neq)]> = {ift_value:.15f}")
    print(f"Deviation from 1                    = {abs(1.0 - ift_value):.5e}\n")
    
    print("=== Generalized Second Law (Maximum Work Theorem) ===")
    print(f"Average Work <W>                    = {avg_W:.6f}")
    print(f"Average Non-Eq Free Energy <Delta f_neq>= {avg_Deltaf:.6f}\n")
    
    print("--- Thermodynamic Cost Breakdown ---")
    print(f"Classical Free Energy (Delta F_eq)  = {DeltaF_eq:.6f}")
    print(f"Coherence cost (1/beta)<Delta c>    = {(1/beta)*avg_C:.6f}")
    print(f"Athermality cost (1/beta)<Delta a>  = {(1/beta)*avg_A:.6f}")
    
    # Summing the components to verify consistency: Delta F_eq + (1/beta)<C> + (1/beta)<A>
    sum_components = DeltaF_eq + (1/beta)*avg_C + (1/beta)*avg_A
    print(f"Sum of components                   = {sum_components:.6f}\n")
    
    # Check Jensen's inequality bound
    thermo_cost = avg_W - avg_Deltaf
    print(f"Dissipated Work <W> - <Delta f_neq>     = {thermo_cost:.6f}")
    
    if thermo_cost >= -1e-10:
        print("Status: SECOND LAW SATISFIED (Jensen's inequality holds)")
    else:
        print("Status: VIOLATION DETECTED (Check numerics or parameters)")
        
    return {
        "ift_value": ift_value,
        "avg_W": avg_W,
        "avg_Deltaf": avg_Deltaf,
        "avg_C": avg_C,
        "avg_A": avg_A,
        "dissipated_work": thermo_cost
    }

def verify_open_dft(result, beta, epsilon=1e-12, print_diagnostics=True):
    """
    Verifies DFT for open quantum systems.
    P_F / P_B = exp[ beta( W - Deltaf ) ]
    """
    df_fwd = result["df_traj"]
    DeltaF = result["DeltaF"]

    lhs_vals, rhs_vals, W_vals, Deltaf_vals = [], [], [], []
    discarded = []

    for _, row in df_fwd.iterrows():
        i, m, mu = int(row["i"]), int(row["m"]), int(row["mu"])
        j, n, nu = int(row["j"]), int(row["n"]), int(row["nu"])

        pf, pb = row["p_gamma"], row["p_gamma_bwd"]
        W, Deltaf = row["W"], row["Deltaf"]

        if pf <= epsilon or pb <= epsilon:
            discarded.append(((i, m, mu, j, n, nu), "Outside common support"))
            continue

        lhs = np.log(pf) - np.log(pb)
        rhs = beta * (W - Deltaf)

        lhs_vals.append(lhs)
        rhs_vals.append(rhs)
        W_vals.append(W)
        Deltaf_vals.append(Deltaf)

    lhs_vals = np.array(lhs_vals)
    rhs_vals = np.array(rhs_vals)
    W_vals   = np.array(W_vals)
    Deltaf_vals = np.array(Deltaf_vals)

    distance = lhs_vals - rhs_vals

    print("=== Open System DFT Verification ===")
    print(f"Max plane distance  = {np.max(np.abs(distance)):.2e}")
    print(f"Mean plane distance = {np.mean(np.abs(distance)):.2e}")

    # Plotting
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(W_vals, Deltaf_vals, lhs_vals, s=60, label="Trajectories")
    
    # Plane mesh
    W_grid, Deltaf_grid = np.meshgrid(
        np.linspace(min(W_vals), max(W_vals), 10),
        np.linspace(min(Deltaf_vals), max(Deltaf_vals), 10)
    )
    Z_plane = beta * (W_grid - Deltaf_grid)
    ax.plot_surface(W_grid, Deltaf_grid, Z_plane, alpha=0.3, color='orange')

    ax.set_xlabel("Stochastic Work W")
    ax.set_ylabel(r"$\Delta f_\gamma$")
    ax.set_zlabel(r"$\ln(\mathcal{P} / \mathcal{P}^*)$")
    ax.set_title("Open System Detailed Fluctuation Theorem")
    plt.show()

    return {"distance": distance, "discarded": discarded}

def bayes_trajectory_ift_comparison(H_S_initial, H_S_final, H_R, U_SR, rho_S_initial, beta):
    eigvals_rho0, eigvecs_rho0 = rho_S_initial.eigenstates()
    eigvals_H0, eigvecs_H0 = H_S_initial.eigenstates()
    eigvals_Hf, eigvecs_Hf = H_S_final.eigenstates()
    eigvals_HR, eigvecs_HR = H_R.eigenstates()

    dimS = len(eigvals_H0)
    dimR = len(eigvals_HR)

    Z_R = np.sum(np.exp(-beta * eigvals_HR))
    rho_R_initial = (-beta * H_R).expm() / Z_R
    eigvals_rhoR = np.exp(-beta * eigvals_HR) / Z_R
    
    rho_SR_initial = qt.tensor(rho_S_initial, rho_R_initial)
    rho_SR_tf = U_SR * rho_SR_initial * U_SR.dag()
    sys_indices = list(range(len(rho_S_initial.dims[0])))
    rho_S_tf = rho_SR_tf.ptrace(sys_indices)
    
    eigvals_rhotf, eigvecs_rhotf = rho_S_tf.eigenstates()

    Z_initial = np.sum(np.exp(-beta * eigvals_H0))
    Z_final   = np.sum(np.exp(-beta * eigvals_Hf))
    rho_initial_th = (-beta * H_S_initial).expm() / Z_initial
    rho_final_th   = (-beta * H_S_final).expm() / Z_final
    DeltaF = (-1/beta) * np.log(Z_final / Z_initial)

    rho_initial_diag = sum([eigvecs_H0[m]*eigvecs_H0[m].dag() * qt.expect(rho_S_initial, eigvecs_H0[m]) for m in range(dimS)])
    rho_final_diag   = sum([eigvecs_Hf[n]*eigvecs_Hf[n].dag() * qt.expect(rho_S_tf, eigvecs_Hf[n]) for n in range(dimS)])

    states_i_mu = [[qt.tensor(eigvecs_rho0[i], eigvecs_HR[mu]) for mu in range(dimR)] for i in range(dimS)]
    states_j_nu = [[qt.tensor(eigvecs_rhotf[j], eigvecs_HR[nu]) for nu in range(dimR)] for j in range(dimS)]

    rows = []
    
    for i in range(dimS):
        p_i = eigvals_rho0[i]
        for m in range(dimS):
            overlap_initial = np.abs(eigvecs_H0[m].overlap(eigvecs_rho0[i]))**2
            p_diag_initial = qt.expect(rho_initial_diag, eigvecs_H0[m])
            p_th_initial   = qt.expect(rho_initial_th, eigvecs_H0[m])
            for mu in range(dimR):
                p_mu = eigvals_rhoR[mu]
                for j in range(dimS):
                    p_j = eigvals_rhotf[j]
                    for n in range(dimS):
                        overlap_final = np.abs(eigvecs_Hf[n].overlap(eigvecs_rhotf[j]))**2
                        p_diag_final = qt.expect(rho_final_diag, eigvecs_Hf[n])
                        p_th_final   = qt.expect(rho_final_th, eigvecs_Hf[n])
                        for nu in range(dimR):
                            p_nu = eigvals_rhoR[nu]
                            
                            transition_fwd = np.abs(states_j_nu[j][nu].overlap(U_SR * states_i_mu[i][mu]))**2
                            
                            P_gamma = p_i * p_mu * overlap_initial * transition_fwd * overlap_final
                            
                            W = (eigvals_Hf[n] - eigvals_H0[m]) + (eigvals_HR[nu] - eigvals_HR[mu])
                            C_gamma = np.log(p_j / p_diag_final) - np.log(p_i / p_diag_initial)
                            A_gamma = np.log(p_diag_final / p_th_final) - np.log(p_diag_initial / p_th_initial)

                            rows.append({"p_gamma": P_gamma, "W": W, "C": C_gamma, "A": A_gamma})

    df_traj = pd.DataFrame(rows)
    
    # Evaluate Exponentials
    active  = df_traj[df_traj["p_gamma"] > 1e-12]
    p_gamma = active["p_gamma"].values
    W       = active["W"].values
    C       = active["C"].values
    A       = active["A"].values
    
    # Delta f_gamma = Delta F_eq + (1/beta)*(C_gamma + A_gamma)
    Deltaf = DeltaF + (1/beta)*(C + A)

    # Standard Jarzynski: < exp[-beta(W - Delta F_eq)] >
    jarzynski_val = np.sum(p_gamma * np.exp(-beta * (W - DeltaF)))
    
    # Generalized IFT: < exp[-beta(W - Delta f_gamma)] >
    ift_val = np.sum(p_gamma * np.exp(-beta * (W - Deltaf)))

    return jarzynski_val, ift_val

def verify_marginal_dft(result, beta, epsilon=1e-12):
    """
    Compute 1D (W, C, A) and 2D joint (W-C, W-A, C-A) marginal fluctuation relations.
    """
    df_traj = result["df_traj"].copy()
    DeltaF = result["DeltaF"]

    # Round keys to 12 decimals so degenerate trajectories group together cleanly
    for col in ["W", "C", "A"]:
        df_traj[f"{col}_key"] = np.round(df_traj[col].astype(float), 12)

    marginal_results = {}

    # --- 1. Marginais 1D ---
    for var in ["W", "C", "A"]:
        grouped = df_traj.groupby(f"{var}_key")
        rows = []
        for val, group in grouped:
            P_F = group["p_gamma"].sum()
            P_B = group["p_gamma_bwd"].sum()

            if P_F < epsilon or P_B < epsilon:
                continue

            lhs = np.log(P_F / P_B)

            # Filter backward support to avoid 0.0 * inf = NaN on pure/zero-prob states
            bwd_sub = group[group["p_gamma_bwd"] > epsilon]
            p_bwd_cond = bwd_sub["p_gamma_bwd"] / P_B

            if var == "W":
                cond_exp = np.sum(p_bwd_cond * np.exp(-(bwd_sub["C"] + bwd_sub["A"])))
                rhs = beta * (val - DeltaF) + np.log(cond_exp)
                classical = beta * (val - DeltaF)
            elif var == "C":
                cond_exp = np.sum(
                    p_bwd_cond * np.exp(beta * (bwd_sub["W"] - DeltaF) - bwd_sub["A"])
                )
                rhs = -val + np.log(cond_exp)
                classical = -val
            elif var == "A":
                cond_exp = np.sum(
                    p_bwd_cond * np.exp(beta * (bwd_sub["W"] - DeltaF) - bwd_sub["C"])
                )
                rhs = -val + np.log(cond_exp)
                classical = -val

            rows.append({var: val, "LHS": lhs, "RHS": rhs, "Baseline": classical})

        marginal_results[var] = pd.DataFrame(rows)

    # --- 2. Marginais Conjuntas 2D ---
    joint_pairs = [("W", "C"), ("W", "A"), ("C", "A")]

    for var1, var2 in joint_pairs:
        grouped = df_traj.groupby([f"{var1}_key", f"{var2}_key"])
        rows = []
        for (val1, val2), group in grouped:
            P_F = group["p_gamma"].sum()
            P_B = group["p_gamma_bwd"].sum()

            if P_F < epsilon or P_B < epsilon:
                continue

            lhs = np.log(P_F / P_B)

            bwd_sub = group[group["p_gamma_bwd"] > epsilon]
            p_bwd_cond = bwd_sub["p_gamma_bwd"] / P_B

            if (var1, var2) == ("W", "C"):
                cond_exp = np.sum(p_bwd_cond * np.exp(-bwd_sub["A"]))
                rhs = beta * (val1 - DeltaF) - val2 + np.log(cond_exp)
            elif (var1, var2) == ("W", "A"):
                cond_exp = np.sum(p_bwd_cond * np.exp(-bwd_sub["C"]))
                rhs = beta * (val1 - DeltaF) - val2 + np.log(cond_exp)
            elif (var1, var2) == ("C", "A"):
                cond_exp = np.sum(p_bwd_cond * np.exp(beta * (bwd_sub["W"] - DeltaF)))
                rhs = -val1 - val2 + np.log(cond_exp)

            rows.append({var1: val1, var2: val2, "LHS": lhs, "RHS": rhs})

        marginal_results[f"{var1}_{var2}"] = pd.DataFrame(rows)

    return marginal_results

def verify_marginal_ift(result, beta, epsilon=1e-12):
    """
    Verifies the Integral Fluctuation Theorem by marginalizing over Work (W).
    Proves that sum_W P(W) * < e^{-beta(W - Delta f)} >_{W, fwd} = 1
    """
    active = result["df_traj"][result["df_traj"]["p_gamma"] > epsilon].copy()
    active["W_key"] = np.round(active["W"].astype(float), 12)
    DeltaF = result["DeltaF"]

    grouped = active.groupby("W_key")
    
    global_ift_sum = 0.0
    
    print("\n=== Marginal IFT Verification (Work) ===")
    
    for w_val, group in grouped:
        P_F_W = group["p_gamma"].sum()
        
        # Forward conditional probability weights: P(Gamma) / P(W)
        p_fwd_cond = group["p_gamma"] / P_F_W
        
        # Exponent: -beta(W - Delta f) = -beta(W - DeltaF) + C + A
        exponent = -beta * (group["W"] - DeltaF) + group["C"] + group["A"]
        
        # Conditional IFT expectation for this specific Work value
        cond_ift = np.sum(p_fwd_cond * np.exp(exponent))
        
        # Contribution to the global sum
        marginal_contribution = P_F_W * cond_ift
        global_ift_sum += marginal_contribution
        
    print(f"Global IFT evaluated via Marginals = {global_ift_sum:.15f}")
    print(f"Deviation from 1                   = {abs(1.0 - global_ift_sum):.5e}")
    
    return global_ift_sum
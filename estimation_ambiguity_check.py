"""Numerical verification of twc2025, Sect. "Channel Estimation and Security Analysis".

The JBF-MC estimator of He & Yuan ("Cascaded Channel Estimation for Large Intelligent
Metasurface Assisted Massive MIMO") recovers (G, H) only up to a diagonal PARAFAC
ambiguity Phi: G' = G Phi, H' = Phi^-1 H. This script checks that the estimation
framework composes with our diagonalization pipeline as claimed in the paper:

  1. Single receiver: the ambiguity is harmless, G' P H' = G P H (Eq. single-rx-invariance)
  2. Multiple receivers, raw estimates: each receiver carries its own Phi_j, so the
     solved P diagonalizes the physical channel of the reference receiver only
     (Eq. mixed-product)
  3. Multiple receivers, aligned estimates: our alignment step Lambda_j restores
     G_hat_j = G_j Phi_1, and the solved P diagonalizes every physical channel
     (Eqs. lambda-estimate, aligned-G)
  4. RIS in series (M = 2..4): per-hop calibration with R >= ceil(N/K) rounds recovers
     the telescoping factors C'_m = Phi_{m+1}^-1 C_m Phi_m; at runtime, fresh random
     P_1..P_{M-1} plus P_M solved on the stored estimates diagonalize the physical
     cascade (Eqs. telescoping-form, cascade-telescoping)
"""

import sys
import numpy as np
from diagonalization import calculate_ris_reflection_matrice, generate_random_channel_matrix

N = 36
K = 4
ETA = 1.0
EXACT_TOL = 1e-8   # "machine precision" claims
FAIL_TOL = 1e-2    # order-unity leakage expected when a claim must NOT hold
SEED = 0

results = []


def simulate_jbfmc(G, H):
    """Model the JBF-MC output: exact channels up to a random diagonal ambiguity Phi."""
    phi = np.random.randn(H.shape[0]) + 1j * np.random.randn(H.shape[0])
    return G @ np.diag(phi), np.diag(1 / phi) @ H


def random_phase_config(eta=1.0):
    return np.diag(eta * np.exp(1j * 2 * np.pi * np.random.rand(N)))


def max_offdiag(A):
    return np.max(np.abs(A - np.diag(np.diag(A))))


def record(name, ok, detail):
    results.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ------------------------------------------------------------------
# 1. Single receiver: ambiguity is invisible
# ------------------------------------------------------------------
def check_single_receiver():
    print("\n1. Single receiver (Eq. single-rx-invariance)")
    H = generate_random_channel_matrix(N, K)
    G = generate_random_channel_matrix(K, N)
    G_p, H_p = simulate_jbfmc(G, H)

    P_any = random_phase_config()
    err = np.max(np.abs(G_p @ P_any @ H_p - G @ P_any @ H))
    record("G' P H' = G P H for arbitrary diagonal P", err < EXACT_TOL, f"max err {err:.1e}")

    P, _ = calculate_ris_reflection_matrice(K, N, 1, [G_p], H_p, ETA)
    off = max_offdiag(G @ P @ H)
    record("P solved on estimates diagonalizes physical channel", off < EXACT_TOL, f"max off-diag {off:.1e}")


# ------------------------------------------------------------------
# 2 + 3. Multiple receivers: raw estimates fail, aligned estimates work
# ------------------------------------------------------------------
def check_multi_receiver(J=2):
    print(f"\n2. Multiple receivers (J={J}), raw estimates (Eq. mixed-product)")
    H = generate_random_channel_matrix(N, K)
    Gs = [generate_random_channel_matrix(K, N) for _ in range(J)]
    estimates = [simulate_jbfmc(G, H) for G in Gs]
    Gs_p = [e[0] for e in estimates]
    H1_p = estimates[0][1]

    P_raw, _ = calculate_ris_reflection_matrice(K, N, J, Gs_p, H1_p, ETA)
    off_ref = max_offdiag(Gs[0] @ P_raw @ H)
    record("reference receiver still diagonal", off_ref < EXACT_TOL, f"max off-diag {off_ref:.1e}")
    for j in range(1, J):
        off = max_offdiag(Gs[j] @ P_raw @ H)
        record(f"receiver {j + 1} physically scrambled (expected)", off > FAIL_TOL, f"max off-diag {off:.1e}")

    print(f"\n3. Multiple receivers (J={J}), aligned estimates (Eqs. lambda-estimate, aligned-G)")
    Gs_hat = [Gs_p[0]]
    for j in range(1, J):
        H_j_p = estimates[j][1]
        lam = np.mean(H_j_p / H1_p, axis=1)  # lambda_{j,n} = phi_{1,n} / phi_{j,n}
        Gs_hat.append(Gs_p[j] @ np.diag(lam))

    P_al, _ = calculate_ris_reflection_matrice(K, N, J, Gs_hat, H1_p, ETA)
    for j in range(J):
        off = max_offdiag(Gs[j] @ P_al @ H)
        record(f"receiver {j + 1} physical channel diagonal", off < EXACT_TOL, f"max off-diag {off:.1e}")


# ------------------------------------------------------------------
# 4. RIS in series: calibration + operational phase
# ------------------------------------------------------------------
def calibrate_chain(H, Cs, G_hop_rxs, G_M, R):
    """Recover H1', the telescoping C'_m = Phi_{m+1}^-1 C_m Phi_m, and G_M'.

    Hop m fixes the upstream configurations, sweeps P_{m-1} over R rounds, aligns the
    rounds to a common ambiguity via the column ratios of G', and extracts C_{m-1}'
    by pseudo-inversion of the stacked system.
    """
    M = len(Cs) + 1
    _, H1_prime = simulate_jbfmc(G_hop_rxs[0], H)

    Cs_prime = []
    Heff_ctrl = H1_prime  # controller-side upstream chain, ambiguity Phi_{m-1}^-1
    Heff_true = H         # physical counterpart
    G_M_prime = None

    for m in range(2, M + 1):
        G_m = G_hop_rxs[m - 1] if m < M else G_M
        rounds = []
        for _ in range(R):
            P_r = random_phase_config()
            G_p, Heff_p = simulate_jbfmc(G_m, Cs[m - 2] @ P_r @ Heff_true)
            rounds.append((P_r, G_p, Heff_p))

        G_ref = rounds[0][1]
        Y_blocks, E_blocks = [], []
        for P_r, G_p, Heff_p in rounds:
            ratio = np.mean(G_p / G_ref, axis=0)  # phi_{r,n} / phi_{ref,n}
            Y_blocks.append(np.diag(ratio) @ Heff_p)
            E_blocks.append(P_r @ Heff_ctrl)
        C_prime = np.hstack(Y_blocks) @ np.linalg.pinv(np.hstack(E_blocks))
        Cs_prime.append(C_prime)

        if m < M:
            P_fix = random_phase_config()
            Heff_ctrl = C_prime @ P_fix @ Heff_ctrl
            Heff_true = Cs[m - 2] @ P_fix @ Heff_true
        else:
            G_M_prime = G_ref

    return H1_prime, Cs_prime, G_M_prime


def check_series(M, n_symbols=3):
    R = int(np.ceil(N / K))
    print(f"\n4. RIS in series, M={M} (R={R} calibration rounds per hop)")
    H = generate_random_channel_matrix(N, K)
    Cs = [generate_random_channel_matrix(N, N) for _ in range(M - 1)]
    G_M = generate_random_channel_matrix(K, N)
    G_hop_rxs = [generate_random_channel_matrix(K, N) for _ in range(M - 1)]

    H1_p, Cs_p, G_M_p = calibrate_chain(H, Cs, G_hop_rxs, G_M, R)

    for t in range(n_symbols):
        Ps_first = [random_phase_config(ETA) for _ in range(M - 1)]

        Heff = H1_p
        for C_p, P in zip(Cs_p, Ps_first):
            Heff = C_p @ P @ Heff
        P_M, _ = calculate_ris_reflection_matrice(K, N, 1, [G_M_p], Heff, ETA)

        cascade = H
        for C, P in zip(Cs, Ps_first):
            cascade = C @ P @ cascade
        cascade = G_M @ P_M @ cascade

        off = max_offdiag(cascade)
        diag_min = np.min(np.abs(np.diag(cascade)))
        record(f"symbol {t + 1}: physical cascade diagonal", off < EXACT_TOL,
               f"max off-diag {off:.1e}, min diag {diag_min:.2f}")


def main():
    np.random.seed(SEED)
    print(f"Estimation ambiguity checks (N={N}, K={K}, eta={ETA}, seed={SEED})")

    check_single_receiver()
    check_multi_receiver(J=2)
    for M in (2, 3, 4):
        check_series(M)

    failed = [name for name, ok in results if not ok]
    print(f"\n{'=' * 60}")
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        for name in failed:
            print(f"  FAILED: {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()

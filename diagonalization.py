import numpy as np
from typing import List, Tuple

tolerance = 1e-4

def calculate_W_single(K: int, N: int, G: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Calculate W matrix for a single receiver.

    Args:
        K: Number of antennas
        N: Number of reflecting elements
        G: Channel matrix from RIS to receiver (KxN)
        H: Channel matrix from transmitter to RIS (NxK)

    Returns:
        W: The W matrix as defined in equation (8) of the paper
    """
    W = np.zeros((N, N), dtype=complex)

    for i in range(K):
        for j in range(K):
            if i != j:
                # * g_j ⊙ h_i^T
                temp = np.multiply(G[j, :], H[:, i].T)
                # * (g_j ⊙ h_i^T)^H (g_j ⊙ h_i^T)
                W += np.outer(temp.conj(), temp)

    return W

def calculate_W_multiple(K: int, N: int, J: int, Gs: List[np.ndarray], H: np.ndarray) -> np.ndarray:
    """
    Calculate combined W matrix for multiple receivers.

    Args:
        K: Number of antennas
        N: Number of reflecting elements
        J: Number of receivers
        Gs: List of channel matrices from RIS to each receiver [G_1, G_2, ..., G_J]
        H: Channel matrix from transmitter to RIS

    Returns:
        W: The stacked W matrix for all receivers
    """
    W_combined = np.zeros((J * N, N), dtype=complex)

    for j in range(J):
        W_j = calculate_W_single(K, N, Gs[j], H)
        W_combined[j*N:(j+1)*N, :] = W_j

    return W_combined

def calculate_A_total_power_single(K: int, N: int, G: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Build A such that ||G diag(p) H||_F^2 = p^H A p (per Erika Scaltrito's thesis, sec. 3.2.1)."""
    A = np.zeros((N, N), dtype=complex)
    for i in range(K):
        g_i = G[i, :]
        for j in range(K):
            h_j = H[:, j]
            v = g_i * h_j.T
            A += np.outer(v.conj(), v)
    return A


def calculate_A_total_power_multiple(K: int, N: int, Gs: List[np.ndarray], H: np.ndarray) -> np.ndarray:
    A = np.zeros((N, N), dtype=complex)
    for G in Gs:
        A += calculate_A_total_power_single(K, N, G, H)
    return A


def choose_a_in_null_space(
    null_space_basis: np.ndarray,
    Gs: List[np.ndarray],
    H: np.ndarray,
    K: int,
    method: str = "random",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pick null-space coefficients `a` so that p = U a respects the diagonalization
    constraint. `random` draws Gaussian (PLS-friendly). `max_gain` picks the `a`
    that maximizes sum_j ||G_j diag(p) H||_F^2 (top eigenvector of the projected
    total-power form). `max_gain_fair` picks the `a` that maximizes
    min_j ||G_j diag(p) H||_F^2 across the receivers in Gs. Both optimized methods
    are deterministic, destroy multiplicative randomness, and are useful only for
    best-case SNR characterization (Erika Scaltrito's thesis sec. 3.2.1)."""
    d = null_space_basis.shape[1]

    if method == "random":
        if rng is None:
            return np.random.normal(0, 1, (d,)) + 1j * np.random.normal(0, 1, (d,))
        return rng.normal(0, 1, (d,)) + 1j * rng.normal(0, 1, (d,))

    if method == "max_gain":
        A = calculate_A_total_power_multiple(K, null_space_basis.shape[0], Gs, H)
        M = null_space_basis.conj().T @ A @ null_space_basis
        vals, vecs = np.linalg.eigh(M)
        return vecs[:, np.argmax(vals)]

    if method == "max_gain_fair":
        if d == 1:
            return np.array([1.0 + 0j])
        if len(Gs) <= 1:
            # Single receiver: max-min == max sum == leading eigvec of M
            A = calculate_A_total_power_multiple(K, null_space_basis.shape[0], Gs, H)
            M = null_space_basis.conj().T @ A @ null_space_basis
            vals, vecs = np.linalg.eigh(M)
            return vecs[:, np.argmax(vals)]

        # Per-receiver gain matrices, projected into null space
        Ms = [null_space_basis.conj().T
              @ calculate_A_total_power_single(K, null_space_basis.shape[0], G, H)
              @ null_space_basis for G in Gs]

        candidates = []
        for M_j in Ms:
            vals, vecs = np.linalg.eigh(M_j)
            for i in range(min(5, d)):
                candidates.append(vecs[:, -i - 1])

        rng_cand = rng if rng is not None else np.random.default_rng(42)
        n_random = max(0, min(100, d * 10) - len(candidates))
        for _ in range(n_random):
            c = rng_cand.normal(0, 1, (d,)) + 1j * rng_cand.normal(0, 1, (d,))
            candidates.append(c / (np.linalg.norm(c) + 1e-12))

        best_a, best_min = None, -np.inf
        for c in candidates:
            gains = [float(np.real(c.conj().T @ M_j @ c)) for M_j in Ms]
            mg = min(gains)
            if mg > best_min:
                best_min, best_a = mg, c
        return best_a if best_a is not None else candidates[0]

    raise ValueError(f"Unknown method: {method}")


def generate_random_channel_matrix(rows: int, cols: int) -> np.ndarray:
    """
    Generate a random complex channel matrix.

    Args:
        rows: Number of rows
        cols: Number of columns

    Returns:
        Random complex channel matrix
    """
    return (np.random.normal(0, 1, (rows, cols)) + 1j * np.random.normal(0, 1, (rows, cols))) / np.sqrt(2)

def calculate_ris_reflection_matrice(
    K: int,
    N: int,
    J: int,
    Gs: List[np.ndarray],
    H: np.ndarray,
    eta: float,
    method: str = "random",
) -> Tuple[np.ndarray, float]:
    """
    Calculate reflection matrices for M RIS surfaces.

    Args:
        K: Number of antennas
        N: Number of reflecting elements per RIS
        J: Number of receivers
        Gs: List of channel matrices from last RIS to receivers [G_1, G_2, ..., G_J]
        H: Channel matrix from transmitter to first RIS
        eta: Reflection efficiency

    Returns:
        P: diagonal reflection matrice
        dor: Degree of randomness achieved
    """
    # No receivers, we setup the RIS randomly
    if J == 0:
        # todo correct dor
        return np.diag(random_reflection_vector(N, eta)), 0

    W = calculate_W_multiple(K, N, J, Gs, H)
    R, sigma, Vh = np.linalg.svd(W)

    # * last N-JK²+JK columns of R and rows of Vh
    null_space_dim = N - J*K**2 + J*K
    if null_space_dim <= 0:
        raise ValueError(f"No solution exists. Need more reflecting elements. Current: {N}, Required: >{J*K**2 - J*K} ({J}*({K}^2 - {K}))")

    first_singular_values = sigma[:N - null_space_dim]
    last_singular_values = sigma[-null_space_dim:]
    first_all_are_not_zero = np.all(first_singular_values >= tolerance)
    last_all_are_zero = np.all(last_singular_values < tolerance)

    # if not first_all_are_not_zero or not last_all_are_zero:
    #     raise ValueError(f"Invalid singular values. First: {np.round(first_singular_values, 2)}, Last: {np.round(last_singular_values, 2)}")

    null_space_basis_old = R[:, -null_space_dim:] # * paper method
    null_space_basis = Vh[-null_space_dim:, :].T.conj()

    # print(f"N: {N}, J: {J}, K: {K}, null_space_dim: {null_space_dim}")
    # print(f"W shape: {W.shape}, null_space_basis_old shape: {null_space_basis_old.shape}, null_space_basis shape: {null_space_basis.shape}")
    # print(f"R shape: {R.shape}, sigma shape: {sigma.shape}, Vh shape: {Vh.shape}")

    if null_space_basis.shape != (N, null_space_dim):
        raise ValueError(f"Invalid null space basis shape: {null_space_basis.shape}, should be ({N}, {null_space_dim})")

    a = choose_a_in_null_space(null_space_basis, Gs, H, K, method=method)

    p_unnormalized = null_space_basis @ a
    p = eta * p_unnormalized / np.max(np.abs(p_unnormalized))
    P = np.diag(p)
    dor = 2 * null_space_dim
    return P, dor

def compute_optimal_p_max_gain_fair(
    null_space_basis: np.ndarray, Gs: List[np.ndarray], H: np.ndarray, K: int, eta: float
) -> np.ndarray:
    """Convenience: compute the single deterministic p that the max_gain_fair criterion produces."""
    a = choose_a_in_null_space(null_space_basis, Gs, H, K, method="max_gain_fair")
    p_unnormalized = null_space_basis @ a
    return eta * p_unnormalized / np.max(np.abs(p_unnormalized))


def compute_null_space_basis(K: int, N: int, J: int, Gs: List[np.ndarray], H: np.ndarray) -> np.ndarray:
    """
    Compute null space basis for batch P generation. Call once, reuse for all symbols.

    Returns:
        null_space_basis: (N, null_space_dim) array, or None if J=0
    """
    if J == 0:
        return None

    W = calculate_W_multiple(K, N, J, Gs, H)
    _, _, Vh = np.linalg.svd(W)
    null_space_dim = N - J*K**2 + J*K
    if null_space_dim <= 0:
        raise ValueError(f"No solution exists. Need more reflecting elements. Current: {N}, Required: >{J*K**2 - J*K} ({J}*({K}^2 - {K}))")
    return Vh[-null_space_dim:, :].T.conj()


def batch_generate_p_vectors(null_space_basis: np.ndarray, num_samples: int, eta: float) -> np.ndarray:
    """
    Generate batch of p vectors (diagonal of P matrices) from precomputed null space.

    Args:
        null_space_basis: (N, null_space_dim) from compute_null_space_basis
        num_samples: number of p vectors to generate
        eta: reflection efficiency

    Returns:
        p_batch: (num_samples, N) array of reflection coefficient vectors
    """
    if null_space_basis is None:
        # No receivers case - random reflection
        N = 36  # fallback, shouldn't happen in practice
        return eta * np.exp(1j * np.random.uniform(0, 2*np.pi, (num_samples, N)))

    N, null_space_dim = null_space_basis.shape

    # Generate all random a vectors at once
    a_batch = (np.random.normal(0, 1, (num_samples, null_space_dim)) +
               1j * np.random.normal(0, 1, (num_samples, null_space_dim)))

    # Compute p = null_space_basis @ a for all samples
    p_unnormalized = a_batch @ null_space_basis.T  # (num_samples, N)

    # Normalize each by its infinity norm
    max_abs = np.max(np.abs(p_unnormalized), axis=1, keepdims=True)
    p_batch = eta * p_unnormalized / max_abs

    return p_batch


def random_reflection_vector(N: int, eta: float) -> np.ndarray:
    """
    Generate a random reflection vector.

    Args:
        N: Number of reflecting elements
        eta: Reflection efficiency

    Returns:
        Random reflection vector of length N
    """
    absorptions = np.random.uniform(0, 1, N)
    phases = np.random.uniform(0, 2 * np.pi, N)
    # # * p_m[i] = eta * r_i * exp(j*theta_i)
    return eta * absorptions * np.exp(1j * phases)

def calculate_multi_ris_reflection_matrices(
    K: int,
    N: int,
    J: int,
    M: int,
    Gs: List[np.ndarray],
    H: np.ndarray,
    eta: float,
    Cs: List[np.ndarray]
) -> Tuple[List[np.ndarray], float]:
    """
    Calculate reflection matrices for M RIS surfaces.

    Args:
        K: Number of antennas
        N: Number of reflecting elements per RIS
        J: Number of receivers
        M: Number of RIS surfaces
        Gs: List of channel matrices from last RIS to receivers [G_1, G_2, ..., G_J]
        H: Channel matrix from transmitter to first RIS
        eta: Reflection efficiency
        Cs: List of M-1 inter-RIS channel matrices [C_1, C_2, ..., C_(M-1)], where C_i is the channel between RIS i and i+1

    Returns:
        Ps: List of M diagonal reflection matrices [P_1, P_2, ..., P_M]
        dor: Degree of randomness achieved
    """
    if len(Cs) != M-1:
        raise ValueError(f"Expected {M-1} inter-RIS channel matrices, got {len(Cs)}")

    ps = []
    S = np.eye(N)

    # * Generate M-1 random reflection vectors
    for i in range(M-1):
        p_m = random_reflection_vector(N, eta)
        ps.append(p_m)
        S = S @ np.diag(p_m) @ Cs[i]

    Gs_prime = [G @ S for G in Gs]

    # * Calculate the last reflection matrix
    P_final, dor = calculate_ris_reflection_matrice(K, N, J, Gs_prime, H, eta)
    p_final = np.diag(P_final)
    ps.append(p_final)

    Ps = []
    for pm in ps:
        Ps.append(np.diag(pm))

    return Ps, dor

def unify_ris_reflection_matrices(
    Ps: List[np.ndarray],
    Cs: List[np.ndarray]
) -> np.ndarray:
    """
    Unify reflection matrices into a single matrix.

    Args:
        Ps: List of reflection matrices [P_1, P_2, ..., P_M]
        Cs: List of M-1 inter-RIS channel matrices [C_1, C_2, ..., C_(M-1)], where C_i is the channel between RIS i and i+1

    Returns:
        P: Combined reflection matrix
    """
    P = Ps[0]
    for i in range(len(Ps)-1):
        P = P @ Cs[i] @ Ps[i+1]
    return P

def verify_matrix_is_diagonal(effective_channel: np.ndarray) -> bool:
    off_diag_sum = np.sum(np.abs(effective_channel - np.diag(np.diag(effective_channel))))
    return off_diag_sum < tolerance

def verify_multi_ris_diagonalization(
    Ps: List[np.ndarray],
    Gs: List[np.ndarray],
    H: np.ndarray,
    Cs: List[np.ndarray]
) -> List[bool]:
    """
    Verify that G(P_1C_1P_2C_2...P_M)H is diagonal for all receivers.

    Args:
        Ps: List of reflection matrices [P_1, P_2, ..., P_M]
        Gs: List of channel matrices from RIS to receivers
        H: Channel matrix from transmitter to RIS
        Cs: List of M-1 inter-RIS channel matrices [C_1, C_2, ..., C_(M-1)], where C_i is the channel between RIS i and i+1

    Returns:
        List of boolean values indicating if effective channel is diagonal for each receiver
    """
    results = []

    P = unify_ris_reflection_matrices(Ps, Cs)
    for G in Gs:
        effective_channel = G @ P @ H
        results.append(verify_matrix_is_diagonal(effective_channel))
    return results

def print_effective_channel(effective_channel: np.ndarray):
    """
    Print the effective channel matrix GPH.

    Args:
        G: Channel matrix from RIS to receiver
        H: Channel matrix from transmitter to RIS
        P: Reflection matrix
    """
    abs_matrix = np.abs(effective_channel)
    with np.printoptions(precision=2, suppress=False, formatter={'float_kind': lambda x: f'{x:.2e}'}):
        print(abs_matrix)

def verify_results(
    Ps: List[np.ndarray],
    Gs: List[np.ndarray],
    H: np.ndarray,
    Cs: List[np.ndarray]
):
    """
    Verify diagonalization results and print effective channel matrix for each receiver.

    Args:
        Ps: List of reflection matrices
        Gs: List of channel matrices from RIS to receivers
        H: Channel matrix from transmitter to RIS
        Cs: List of M-1 inter-RIS channel matrices [C_1, C_2, ..., C_(M-1)], where C_i is the channel between RIS i and i+1
    """
    diagonalization_results = verify_multi_ris_diagonalization(Ps, Gs, H, Cs)

    if all(diagonalization_results):
        print("Diagonalization successful for ALL receivers")
    elif any(diagonalization_results):
        print("Diagonalization successful for SOME receivers")
    else:
        print("Diagonalization successful for NO receivers")

    print("Individual results:", [bool(x) for x in diagonalization_results])

    print("\nEffective channel matrix for first receiver:")
    P = unify_ris_reflection_matrices(Ps, Cs)
    print_effective_channel(Gs[0] @ P @ H)

def main():
    N = 16    # * Number of reflecting elements
    K = 2     # * Number of antennas
    J = 2     # * Number of receivers
    M = 2     # * Number of RIS surfaces
    E = 10    # * Number of eavesdroppers
    eta = 0.9 # * Reflection efficiency

    print(f"Parameters: \n- RIS surfaces = {M}\n- Elements per RIS = {N}\n- Reflection efficiency = {eta}\n- Receiver Antennas = {K}")

    H = generate_random_channel_matrix(N, K)
    Gs = [generate_random_channel_matrix(K, N) for _ in range(J)]
    Es = [generate_random_channel_matrix(K, N) for _ in range(E)]
    Cs = [generate_random_channel_matrix(N, N) for _ in range(M-1)]

    try:
        Ps, dor = calculate_multi_ris_reflection_matrices(K, N, J, M, Gs, H, eta, Cs)
        print(f"Degree of Randomness (DoR): {dor}")

        print(f"\n{J} Legitimate Receivers:")
        verify_results(Ps, Gs, H, Cs)

        print(f"\n{E} End Eavesdroppers:")
        verify_results(Ps, Es, H, Cs)

        if M > 1:
            print(f"\n{E} Intermediate Eavesdroppers:")
            verify_results(Ps[1:], Es, H, Cs[1:])

    except ValueError as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

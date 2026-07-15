import numpy as np
from diagonalization import (
    calculate_ris_reflection_matrice,
    verify_matrix_is_diagonal,
    print_effective_channel,
    generate_random_channel_matrix,
)
from quantization import quantize_phases, quantize_and_repair


def offdiag_ratio(effective_channel: np.ndarray) -> float:
    """||offdiag||_F / ||full||_F of the effective channel."""
    off = effective_channel - np.diag(np.diag(effective_channel))
    return float(np.linalg.norm(off) / max(np.linalg.norm(effective_channel), 1e-30))


def max_codebook_distance(p: np.ndarray, bits: int) -> float:
    """Largest distance of any phase of p from the 2^bits uniform codebook."""
    step = 2.0 * np.pi / 2 ** bits
    residual = np.angle(p) / step
    return float(np.max(np.abs(residual - np.round(residual))) * step)


def main():
    # --- 1. SETUP PARAMETERS ---
    # Repair feasibility: N > 2*J*K*(K-1) = 2*2*4*3 = 96, so N = 144 (12x12)
    N = 144   # Number of RIS elements
    K = 4     # Number of antennas
    J = 2     # Number of receivers
    eta = 1.0 # Reflection efficiency for the tests

    np.random.seed(0)

    print(f"Test Phase Quantization: {K} antennas, {N} RIS elements, {J} receivers")
    print("Rounding leaves the null space; repair (fixed b-bit phases, re-solved")
    print("real amplitudes) returns to it exactly: C diag(e^{j phi}) a = 0, a real.")

    # --- 2. TRUE CHANNELS ---
    H = generate_random_channel_matrix(N, K)
    Gs = [generate_random_channel_matrix(K, N) for _ in range(J)]

    SEP = "=" * 60

    # --- 3. TEST 1: CONTINUOUS p (baseline) ---
    print(f"\n{SEP}")
    print("[Test 1: continuous p from the null space]")
    P_cont, dor = calculate_ris_reflection_matrice(K, N, J, Gs, H, eta)
    p_cont = np.diag(P_cont)
    print(f"DoR: {dor}")
    diag_power_cont = None
    for j, G in enumerate(Gs):
        C = G @ P_cont @ H
        if j == 0:
            diag_power_cont = np.linalg.norm(np.diag(C)) ** 2
        print(f"  G{j+1} — diagonal: {verify_matrix_is_diagonal(C)}  "
              f"(off-diag ratio {offdiag_ratio(C):.2e})")
    print_effective_channel(Gs[0] @ P_cont @ H)

    # --- 4. TEST 2: PHASE ROUNDING (Imelda's quantizer) ---
    # Expected: p leaves the null space -> off-diagonal leakage grows as
    # bits shrink; verify_matrix_is_diagonal fails.
    print(f"\n{SEP}")
    print("[Test 2: rounding the phases of the continuous p]")
    for bits in (3, 2, 1):
        p_round = quantize_phases(p_cont, bits)
        results = []
        for G in Gs:
            C = G @ np.diag(p_round) @ H
            results.append((verify_matrix_is_diagonal(C), offdiag_ratio(C)))
        summary = ", ".join(f"G{j+1}: diag={ok} ratio={r:.3f}"
                            for j, (ok, r) in enumerate(results))
        print(f"  b={bits}: {summary}")
    print("  -> Effective channel at b=1 (leakage everywhere):")
    print_effective_channel(Gs[0] @ np.diag(quantize_phases(p_cont, 1)) @ H)

    # --- 5. TEST 3: QUANTIZE AND REPAIR ---
    # Expected: phases stay exactly on the codebook (up to the +pi fold of
    # negative amplitudes) AND the diagonalization is exact again. The cost
    # is diagonal power vs the continuous p (needs amplitude control).
    print(f"\n{SEP}")
    print("[Test 3: repair — fixed quantized phases, re-solved amplitudes]")
    for bits in (3, 2, 1):
        p_rep = quantize_and_repair(p_cont, bits, K, Gs, H, eta)
        codebook_dist = max_codebook_distance(p_rep, bits)
        results = []
        for G in Gs:
            C = G @ np.diag(p_rep) @ H
            results.append((verify_matrix_is_diagonal(C), offdiag_ratio(C)))
        C0 = Gs[0] @ np.diag(p_rep) @ H
        power_db = 10 * np.log10(np.linalg.norm(np.diag(C0)) ** 2 / diag_power_cont)
        summary = ", ".join(f"G{j+1}: diag={ok} ratio={r:.2e}"
                            for j, (ok, r) in enumerate(results))
        print(f"  b={bits}: {summary}")
        print(f"        phases on codebook (max distance {codebook_dist:.2e} rad), "
              f"diag power vs continuous: {power_db:+.2f} dB")
        assert all(ok for ok, _ in results), "Repair failed to diagonalize!"
        assert codebook_dist < 1e-9, "Repaired phases left the codebook!"
    print("=> Repair keeps b-bit phases with EXACT diagonalization.")

    # --- 6. TEST 4: FEASIBILITY LIMIT ---
    # Repair consumes 2*J*K*(K-1) real degrees of freedom out of N real
    # amplitudes. With N = 36, K = 4: J = 1 fits (24 < 36), J = 2 does not
    # (96 > 36) — relevant when choosing N for quantized-hardware scenarios.
    print(f"\n{SEP}")
    print("[Test 4: feasibility N > 2*J*K*(K-1)]")
    N_small = 36
    H_s = generate_random_channel_matrix(N_small, K)
    Gs_s = [generate_random_channel_matrix(K, N_small) for _ in range(J)]

    P_s, _ = calculate_ris_reflection_matrice(K, N_small, 1, Gs_s[:1], H_s, eta)
    p_s = quantize_and_repair(np.diag(P_s), 1, K, Gs_s[:1], H_s, eta)
    C = Gs_s[0] @ np.diag(p_s) @ H_s
    print(f"  N={N_small}, J=1: repair works, diagonal: {verify_matrix_is_diagonal(C)} "
          f"({N_small} > 2*1*{K}*{K - 1} = {2 * 1 * K * (K - 1)})")

    P_s2, _ = calculate_ris_reflection_matrice(K, N_small, J, Gs_s, H_s, eta)
    try:
        quantize_and_repair(np.diag(P_s2), 1, K, Gs_s, H_s, eta)
        print("  N=36, J=2: UNEXPECTEDLY feasible?!")
    except ValueError as e:
        print(f"  N={N_small}, J=2: correctly rejected -> {e}")


if __name__ == "__main__":
    main()

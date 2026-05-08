import os
import numpy as np
import matplotlib.pyplot as plt
import random
from typing import Callable
from multiprocess import Pool, cpu_count
import time
from tqdm import tqdm
from diagonalization import (
    calculate_multi_ris_reflection_matrices,
    generate_random_channel_matrix,
    unify_ris_reflection_matrices
)
from noise_power_utils import (
    create_random_noise_vector_from_snr,
)


def configure_latex():
    """Configure matplotlib to use LaTeX for better text rendering."""
    try:
        plt.rcParams['text.usetex'] = True
        plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
        plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    except Exception:
        plt.rcParams['text.usetex'] = False


num_symbols=1000000
max_cpu_count = 64
n_processes = min(cpu_count(), max_cpu_count)

def simulate_ssk_transmission(K: int, noise: np.ndarray, calculate_detected_id: Callable[[np.ndarray, np.ndarray], float], Pt_dbm = 0.0):
    n_bits = int(np.log2(K))
    if 2**n_bits != K:
        raise ValueError(f"K must be a power of 2, got {K}")
    bit_mappings = np.array([format(i, f'0{n_bits}b') for i in range(K)])
    true_bits = np.random.randint(0, 2, n_bits)
    true_bits_str = ''.join(map(str, true_bits))
    true_idx = np.where(bit_mappings == true_bits_str)[0][0]

    x = np.zeros(K)
    x[true_idx] = 1
    Pt_mw = 10**(Pt_dbm/10)
    x = x * np.sqrt(Pt_mw)

    detected_idx = calculate_detected_id(x, noise)

    detected_bits = np.array(list(bit_mappings[detected_idx])).astype(int)
    errors = np.sum(detected_bits != true_bits)
    return errors / n_bits

def calculate_confidence_interval(error_rates, confidence=0.95):
    """
    Calculate the confidence interval for a list of error rates.

    Args:
        error_rates: List of error rates from individual trials
        confidence: Confidence level (default: 0.95 for 95% confidence interval)

    Returns:
        tuple: (mean, lower_bound, upper_bound)
    """
    n = len(error_rates)
    mean = np.mean(error_rates)
    if n <= 1:
        return mean, mean, mean

    z = 1.96 if confidence == 0.95 else -1 * np.sqrt(2) * np.log((1 - confidence) / 2)

    std_error = np.std(error_rates, ddof=1) / np.sqrt(n)
    margin = z * std_error

    return mean, mean - margin, mean + margin

def simulate_ssk_transmission_reflection(K: int, effective_channel: np.ndarray, noise: np.ndarray, Pt_dbm = 0.0, print_y = False):
    if effective_channel.shape != (K, K):
        raise ValueError(f"Reflection: Effective channel shape must be ({K}, {K}), but got {effective_channel.shape}")

    def calculate_detected_id(x: np.ndarray, noise: np.ndarray):
        y = effective_channel @ x + noise
        if (print_y): 
            from diagonalization import print_effective_channel 
            print('x:')
            print_effective_channel(x)
            print('noise:')
            print_effective_channel(noise)
            print('y:')
            print_effective_channel(y)
            print('effective channel:')
            print_effective_channel(effective_channel)
        return np.argmax(np.abs(y)**2)

    return simulate_ssk_transmission(K, noise, calculate_detected_id, Pt_dbm)

def simulate_ssk_transmission_direct(K: int, B: np.ndarray, effective_channel: np.ndarray, noise: np.ndarray, Pt_dbm = 0.0):
    if B.shape != (K, K):
        raise ValueError(f"Direct: B shape must be ({K}, {K}), but got {B.shape}")

    if effective_channel.shape != (K, K):
        raise ValueError(f"Direct: Effective channel shape must be ({K}, {K}), but got {effective_channel.shape}")

    def calculate_detected_id(x: np.ndarray, noise: np.ndarray):
        Pt_mw = 10**(Pt_dbm/10)
        sqrt_Pt = np.sqrt(Pt_mw)

        y = (B + effective_channel) @ x + noise
        distances = np.array([np.linalg.norm(y - sqrt_Pt * B[:, i]) for i in range(K)])
        return np.argmin(distances)

    return simulate_ssk_transmission(K, noise, calculate_detected_id, Pt_dbm)


def simulate_ssk_batch_direct(K: int, B: np.ndarray, effective_channel: np.ndarray, noise_batch: np.ndarray, Pt_dbm = 0.0) -> float:
    """
    Vectorized SSK simulation for direct channel. Processes all symbols at once.

    Args:
        K: Number of antennas
        B: Direct channel matrix (K, K)
        effective_channel: RIS effective channel (K, K), can be zeros
        noise_batch: Noise matrix (num_symbols, K)
        Pt_dbm: Transmit power in dBm

    Returns:
        BER (bit error rate)
    """
    num_symbols = noise_batch.shape[0]
    n_bits = int(np.log2(K))
    Pt_mw = 10 ** (Pt_dbm / 10)
    sqrt_Pt = np.sqrt(Pt_mw)

    H_total = B + effective_channel

    # Generate all true antenna indices at once
    true_indices = np.random.randint(0, K, num_symbols)

    # Compute received signal for all symbols: y = H[:, true_idx] * sqrt_Pt + noise
    # H_total[:, true_indices] gives (K, num_symbols), transpose to (num_symbols, K)
    y_all = sqrt_Pt * H_total[:, true_indices].T + noise_batch  # (num_symbols, K)

    # Reference signals for detection: sqrt_Pt * B[:, k] for each k
    # B is (K, K), we want (K, K) where each column is a reference
    references = sqrt_Pt * B  # (K, K)

    # Compute distances: ||y - ref_k||^2 for all symbols and all k
    # y_all: (num_symbols, K), references: (K, K)
    # Expand: y_all[:, None, :] - references.T[None, :, :] -> (num_symbols, K, K)
    diff = y_all[:, None, :] - references.T[None, :, :]  # (num_symbols, K, K)
    distances = np.sum(np.abs(diff) ** 2, axis=2)  # (num_symbols, K)

    # Detect: argmin over K
    detected_indices = np.argmin(distances, axis=1)  # (num_symbols,)

    # Count bit errors using XOR
    bit_errors = np.bitwise_xor(true_indices, detected_indices)
    error_counts = np.array([bin(x).count('1') for x in bit_errors])

    return np.sum(error_counts) / (num_symbols * n_bits)


def simulate_ssk_batch_reflection(K: int, effective_channel: np.ndarray, noise_batch: np.ndarray, Pt_dbm = 0.0) -> float:
    """
    Vectorized SSK simulation for reflection-only channel (no direct path).
    Uses energy detection: argmax |y_k|^2

    Args:
        K: Number of antennas
        effective_channel: RIS effective channel (K, K)
        noise_batch: Noise matrix (num_symbols, K)
        Pt_dbm: Transmit power in dBm

    Returns:
        BER (bit error rate)
    """
    num_symbols = noise_batch.shape[0]
    n_bits = int(np.log2(K))
    Pt_mw = 10 ** (Pt_dbm / 10)
    sqrt_Pt = np.sqrt(Pt_mw)

    # Generate all true antenna indices at once
    true_indices = np.random.randint(0, K, num_symbols)

    # Compute received signal: y = H[:, true_idx] * sqrt_Pt + noise
    y_all = sqrt_Pt * effective_channel[:, true_indices].T + noise_batch  # (num_symbols, K)

    # Energy detection: argmax |y_k|^2
    energies = np.abs(y_all) ** 2  # (num_symbols, K)
    detected_indices = np.argmax(energies, axis=1)  # (num_symbols,)

    # Count bit errors
    bit_errors = np.bitwise_xor(true_indices, detected_indices)
    error_counts = np.array([bin(x).count('1') for x in bit_errors])

    return np.sum(error_counts) / (num_symbols * n_bits)


def simulate_ssk_batch_ris(
    K: int,
    B: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    p_batch: np.ndarray,
    noise_batch: np.ndarray,
    Pt_dbm: float = 0.0,
    has_direct_path: bool = True
) -> float:
    """
    Vectorized SSK simulation with per-symbol RIS configurations.

    Args:
        K: Number of antennas
        B: Direct channel (K, K), can be zeros if no direct path
        F: RIS-to-point channel (K, N)
        H: T-to-RIS channel (N, K)
        p_batch: Batch of reflection vectors (num_symbols, N)
        noise_batch: Noise matrix (num_symbols, K)
        Pt_dbm: Transmit power in dBm
        has_direct_path: Whether direct channel B is usable

    Returns:
        BER (bit error rate)
    """
    num_symbols = noise_batch.shape[0]
    n_bits = int(np.log2(K))
    Pt_mw = 10 ** (Pt_dbm / 10)
    sqrt_Pt = np.sqrt(Pt_mw)

    # Compute effective channels for all symbols: F @ diag(p) @ H
    # p_batch: (num_symbols, N), H: (N, K)
    # diag(p) @ H = p[:, :, None] * H[None, :, :] -> (num_symbols, N, K)
    PH_batch = p_batch[:, :, None] * H[None, :, :]  # (num_symbols, N, K)

    # F @ PH: (K, N) @ (num_symbols, N, K) -> (num_symbols, K, K)
    effective_batch = np.einsum('kn,snj->skj', F, PH_batch)  # (num_symbols, K, K)

    # Total channel = B + effective (for each symbol)
    if has_direct_path:
        total_batch = B[None, :, :] + effective_batch  # (num_symbols, K, K)
    else:
        total_batch = effective_batch

    # Generate all true antenna indices
    true_indices = np.random.randint(0, K, num_symbols)

    # Get transmitted column for each symbol: total_batch[s, :, true_idx[s]]
    # Use advanced indexing
    y_signals = sqrt_Pt * total_batch[np.arange(num_symbols), :, true_indices]  # (num_symbols, K)
    y_all = y_signals + noise_batch

    if has_direct_path:
        # Minimum distance detection using B as reference
        references = sqrt_Pt * B  # (K, K)
        diff = y_all[:, None, :] - references.T[None, :, :]  # (num_symbols, K, K)
        distances = np.sum(np.abs(diff) ** 2, axis=2)  # (num_symbols, K)
        detected_indices = np.argmin(distances, axis=1)
    else:
        # Energy detection
        energies = np.abs(y_all) ** 2
        detected_indices = np.argmax(energies, axis=1)

    # Count bit errors
    bit_errors = np.bitwise_xor(true_indices, detected_indices)
    error_counts = np.array([bin(x).count('1') for x in bit_errors])

    return np.sum(error_counts) / (num_symbols * n_bits)

def calculate_single_ber_simulation(snr_db, K, N, J, M, eta=0.9):
    # Ensure seed is within valid range [0, 2^32 - 1]
    unique_seed = (int(time.time() * 1000000) + os.getpid() * 1000 + int(snr_db * 100)) % (2**31 - 1)
    np.random.seed(unique_seed)

    H = generate_random_channel_matrix(N, K)
    Gs = [generate_random_channel_matrix(K, N) for _ in range(J)]
    G = random.choice(Gs)
    Fs = [generate_random_channel_matrix(K, N) for _ in range(M)]
    B = generate_random_channel_matrix(K, K)
    Cs = [generate_random_channel_matrix(N, N) for _ in range(M-1)]
    Ps, _ = calculate_multi_ris_reflection_matrices(
        K, N, J, M, Gs, H, eta, Cs
    )
    P = unify_ris_reflection_matrices(Ps, Cs)

    effective_channel_receiver = G @ P @ H
    effective_channel_eavesdropper = np.zeros((K, K), dtype=np.complex128) # F @ P @ H
    for i in range(M):
        P_to_i = unify_ris_reflection_matrices(Ps[:i+1], Cs[:i])
        effective_channel_eavesdropper += Fs[i] @ P_to_i @ H
    effective_channel_direct = np.zeros((K, K))

    noise = create_random_noise_vector_from_snr(K, snr_db)
    result_receiver = simulate_ssk_transmission_reflection(K, effective_channel_receiver, noise)

    noise = create_random_noise_vector_from_snr(K, snr_db)
    result_eavesdropper = simulate_ssk_transmission_direct(K, B, effective_channel_eavesdropper, noise)

    noise = create_random_noise_vector_from_snr(K, snr_db)
    result_direct = simulate_ssk_transmission_direct(K, B, effective_channel_direct, noise)

    H2 = generate_random_channel_matrix(N, K)
    Gs2 = [generate_random_channel_matrix(K, N) for _ in range(J)]
    G2 = random.choice(Gs2)
    Fs2 = [generate_random_channel_matrix(K, N) for _ in range(M)]
    Cs2 = [generate_random_channel_matrix(N, N) for _ in range(M-1)]
    Ps2, _ = calculate_multi_ris_reflection_matrices(
        K, N, J, M, Gs2, H2, eta, Cs2
    )
    P2 = unify_ris_reflection_matrices(Ps2, Cs2)

    effective_channel_receiver_2 = G2 @ P2 @ H2
    effective_channel_eavesdropper_2 = np.zeros((K, K), dtype=np.complex128) # F @ P @ H
    for i in range(M):
        P_to_i = unify_ris_reflection_matrices(Ps2[:i+1], Cs2[:i])
        effective_channel_eavesdropper_2 += Fs2[i] @ P_to_i @ H2

    effective_channel_receiver_double = effective_channel_receiver + effective_channel_receiver_2
    effective_channel_eavesdropper_double = effective_channel_eavesdropper + effective_channel_eavesdropper_2

    noise = create_random_noise_vector_from_snr(K, snr_db)
    result_receiver_double = simulate_ssk_transmission_reflection(K, effective_channel_receiver_double, noise)

    noise = create_random_noise_vector_from_snr(K, snr_db)
    result_eavesdropper_double = simulate_ssk_transmission_direct(K, B, effective_channel_eavesdropper_double, noise)

    return (
        result_receiver,
        result_eavesdropper,
        result_direct,
        result_receiver_double,
        result_eavesdropper_double
    )

def calculate_ber_simulation(snr_db, K, N, J, M, eta=0.9):
    # results_receiver = []
    # results_eavesdropper = []
    # results_direct = []
    # results_receiver_double = []
    # results_eavesdropper_double = []

    # for _ in range(num_symbols):
    #     result_receiver, result_eavesdropper, result_direct, result_receiver_double, result_eavesdropper_double = calculate_single_ber_simulation(
    #         snr_db, K, N, J, M, eta
    #     )

    #     results_receiver.append(result_receiver)
    #     results_eavesdropper.append(result_eavesdropper)
    #     results_direct.append(result_direct)
    #     results_receiver_double.append(result_receiver_double)
    #     results_eavesdropper_double.append(result_eavesdropper_double)
    pool = Pool(processes=n_processes)
    results = list(tqdm(
        pool.imap(
            lambda _: calculate_single_ber_simulation(snr_db, K, N, J, M, eta),
            range(num_symbols)
        ),
        total=num_symbols,
        desc=f"Processing SNR = {snr_db} dB"
    ))
    results_receiver = [result[0] for result in results]
    results_eavesdropper = [result[1] for result in results]
    results_direct = [result[2] for result in results]
    results_receiver_double = [result[3] for result in results]
    results_eavesdropper_double = [result[4] for result in results]

    result_receiver, lower_receiver, upper_receiver = calculate_confidence_interval(results_receiver)
    result_eavesdropper, lower_eavesdropper, upper_eavesdropper = calculate_confidence_interval(results_eavesdropper)
    result_direct, lower_direct, upper_direct = calculate_confidence_interval(results_direct)
    result_receiver_double, lower_receiver_double, upper_receiver_double = calculate_confidence_interval(results_receiver_double)
    result_eavesdropper_double, lower_eavesdropper_double, upper_eavesdropper_double = calculate_confidence_interval(results_eavesdropper_double)

    return {
        'snr_db': snr_db,
        'receiver': (result_receiver, lower_receiver, upper_receiver),
        'eavesdropper': (result_eavesdropper, lower_eavesdropper, upper_eavesdropper),
        'direct': (result_direct, lower_direct, upper_direct),
        'receiver_double': (result_receiver_double, lower_receiver_double, upper_receiver_double),
        'eavesdropper_double': (result_eavesdropper_double, lower_eavesdropper_double, upper_eavesdropper_double)
    }

def save_ber_data(filename, data):
    """Save BER data to a numpy file"""
    np.savez(
        filename,
        snr_range_db=data['snr_range_db'],
        ber_receiver_mean=data['ber_receiver']['mean'],
        ber_receiver_lower=data['ber_receiver']['lower'],
        ber_receiver_upper=data['ber_receiver']['upper'],
        ber_eavesdropper_mean=data['ber_eavesdropper']['mean'],
        ber_eavesdropper_lower=data['ber_eavesdropper']['lower'],
        ber_eavesdropper_upper=data['ber_eavesdropper']['upper'],
        ber_direct_mean=data['ber_direct']['mean'],
        ber_direct_lower=data['ber_direct']['lower'],
        ber_direct_upper=data['ber_direct']['upper'],
        ber_receiver_double_mean=data['ber_receiver_double']['mean'],
        ber_receiver_double_lower=data['ber_receiver_double']['lower'],
        ber_receiver_double_upper=data['ber_receiver_double']['upper'],
        ber_eavesdropper_double_mean=data['ber_eavesdropper_double']['mean'],
        ber_eavesdropper_double_lower=data['ber_eavesdropper_double']['lower'],
        ber_eavesdropper_double_upper=data['ber_eavesdropper_double']['upper']
    )
    print(f"Data saved to {filename}")

def load_ber_data(filename):
    """Load BER data from a numpy file"""
    try:
        data = np.load(filename)
        return {
            'snr_range_db': data['snr_range_db'],
            'ber_receiver': {
                'mean': data['ber_receiver_mean'],
                'lower': data['ber_receiver_lower'],
                'upper': data['ber_receiver_upper']
            },
            'ber_eavesdropper': {
                'mean': data['ber_eavesdropper_mean'],
                'lower': data['ber_eavesdropper_lower'],
                'upper': data['ber_eavesdropper_upper']
            },
            'ber_direct': {
                'mean': data['ber_direct_mean'],
                'lower': data['ber_direct_lower'],
                'upper': data['ber_direct_upper']
            },
            'ber_receiver_double': {
                'mean': data['ber_receiver_double_mean'],
                'lower': data['ber_receiver_double_lower'],
                'upper': data['ber_receiver_double_upper']
            },
            'ber_eavesdropper_double': {
                'mean': data['ber_eavesdropper_double_mean'],
                'lower': data['ber_eavesdropper_double_lower'],
                'upper': data['ber_eavesdropper_double_upper']
            }
        }
    except (FileNotFoundError, IOError):
        return None
    
def merge_multiple_load_data(filenames, weights):
    """Load BER data from multiple numpy files and merge them
    
    Args:
        filenames: List of filenames to load and merge
        weights: List of weights (number of simulations) for each dataset
    """
    datas = []
    valid_weights = []
    
    for filename, weight in zip(filenames, weights):
        new_data = load_ber_data(filename)
        if new_data is None: continue
        datas.append(new_data)
        valid_weights.append(weight)
    
    if len(datas) == 0: return None
    
    # Check that all datasets have the same SNR range
    base_snr = datas[0]['snr_range_db']
    for data in datas[1:]:
        if not np.array_equal(data['snr_range_db'], base_snr):
            raise ValueError("All datasets must have the same SNR range for merging")
    
    # Convert weights to numpy array for easier computation
    weights_array = np.array(valid_weights)
    total_weight = np.sum(weights_array)
    
    # Merge the data by weighted averaging across all datasets
    merged_data = {
        'snr_range_db': base_snr,
        'ber_receiver': {'mean': [], 'lower': [], 'upper': []},
        'ber_eavesdropper': {'mean': [], 'lower': [], 'upper': []},
        'ber_direct': {'mean': [], 'lower': [], 'upper': []},
        'ber_receiver_double': {'mean': [], 'lower': [], 'upper': []},
        'ber_eavesdropper_double': {'mean': [], 'lower': [], 'upper': []}
    }
    
    # For each SNR point, combine the data from all files
    for snr_idx in range(len(base_snr)):
        for key in ['ber_receiver', 'ber_eavesdropper', 'ber_direct', 'ber_receiver_double', 'ber_eavesdropper_double']:
            # Collect all mean values for this SNR point
            means = np.array([data[key]['mean'][snr_idx] for data in datas])
            lowers = [data[key]['lower'][snr_idx] for data in datas]
            uppers = [data[key]['upper'][snr_idx] for data in datas]
            
            # Calculate weighted mean
            combined_mean = np.sum(means * weights_array) / total_weight
            
            # For confidence intervals, we take the conservative approach of using the widest range
            # Filter out zero values when calculating minimum to avoid zero lower bounds
            non_zero_lowers = [l for l in lowers if l > 0]
            combined_lower = np.min(non_zero_lowers) if len(non_zero_lowers) != 0 else 0
            combined_upper = np.max(uppers)
                        
            merged_data[key]['mean'].append(combined_mean)
            merged_data[key]['lower'].append(combined_lower)
            merged_data[key]['upper'].append(combined_upper)
    
    # Convert lists to numpy arrays for consistency
    for key in ['ber_receiver', 'ber_eavesdropper', 'ber_direct', 'ber_receiver_double', 'ber_eavesdropper_double']:
        merged_data[key]['mean'] = np.array(merged_data[key]['mean'])
        merged_data[key]['lower'] = np.array(merged_data[key]['lower'])
        merged_data[key]['upper'] = np.array(merged_data[key]['upper'])
    
    return merged_data


def plot_ber_curves():
    N = 16    # * Number of reflecting elements
    K = 2     # * Number of antennas
    eta = 0.9 # * Reflection efficiency

    # Configure fonts once at the start
    configure_latex()
    fontsize = 16
    plt.rc('font', **{'size': fontsize})

    for J in range(1, 3):  # * Number of receivers
        for M in range(1, 3):  # * Number of RIS surfaces
            print(f"Processing J={J}, M={M}")

            # Create data directory if it doesn't exist
            import os
            data_dir = "./ber/data"
            os.makedirs(data_dir, exist_ok=True)

            data_filename = f"{data_dir}/ber_data_K{K}_N{N}_J{J}_M{M}.npz"
            weights = [
                    1000000,
                    1000000,
                    1000000
                ]
            # plot_data = load_ber_data(data_filename)
            plot_data = merge_multiple_load_data(
                [
                    f"{data_dir}/ber_data_K{K}_N{N}_J{J}_M{M} - 1.npz", 
                    f"{data_dir}/ber_data_K{K}_N{N}_J{J}_M{M} - 2.npz",
                    f"{data_dir}/ber_data_K{K}_N{N}_J{J}_M{M} - 3.npz"
                ], 
                weights
            )

            if plot_data is None:
                print(f"No existing data found. Running simulations...")
                snr_range_db = np.arange(-10, 31, 2)

                ber_receiver = {'mean': [], 'lower': [], 'upper': []}
                ber_eavesdropper = {'mean': [], 'lower': [], 'upper': []}
                ber_direct = {'mean': [], 'lower': [], 'upper': []}
                ber_receiver_double = {'mean': [], 'lower': [], 'upper': []}
                ber_eavesdropper_double = {'mean': [], 'lower': [], 'upper': []}

                print(f"Using {n_processes} CPU cores for parallel processing.")

                for snr_db in tqdm(snr_range_db, desc="Processing SNR values"):
                    results = calculate_ber_simulation(snr_db, K, N, J, M, eta)
                    ber_receiver['mean'].append(results['receiver'][0])
                    ber_receiver['lower'].append(results['receiver'][1])
                    ber_receiver['upper'].append(results['receiver'][2])

                    ber_eavesdropper['mean'].append(results['eavesdropper'][0])
                    ber_eavesdropper['lower'].append(results['eavesdropper'][1])
                    ber_eavesdropper['upper'].append(results['eavesdropper'][2])

                    ber_direct['mean'].append(results['direct'][0])
                    ber_direct['lower'].append(results['direct'][1])
                    ber_direct['upper'].append(results['direct'][2])

                    ber_receiver_double['mean'].append(results['receiver_double'][0])
                    ber_receiver_double['lower'].append(results['receiver_double'][1])
                    ber_receiver_double['upper'].append(results['receiver_double'][2])

                    ber_eavesdropper_double['mean'].append(results['eavesdropper_double'][0])
                    ber_eavesdropper_double['lower'].append(results['eavesdropper_double'][1])
                    ber_eavesdropper_double['upper'].append(results['eavesdropper_double'][2])

                    # print(f"Processed SNR = {results['snr_db']} dB:\t{results['receiver'][0]:.2f}\t{results['eavesdropper'][0]:.2f}\t{results['direct'][0]:.2f}")

                # Save the data
                plot_data = {
                    'snr_range_db': snr_range_db,
                    'ber_receiver': ber_receiver,
                    'ber_eavesdropper': ber_eavesdropper,
                    'ber_direct': ber_direct,
                    'ber_receiver_double': ber_receiver_double,
                    'ber_eavesdropper_double': ber_eavesdropper_double
                }
                save_ber_data(data_filename, plot_data)
            else:
                print(f"Loading existing data from {data_filename}")
            num_symbols = 0
            for weight in weights: num_symbols+=weight
            # Keep original filename format for compatibility with main.tex
            plt_name = f'SSK BER Performance with RIS (K={K}, N={N}, J={J}, M={M}, num_symbols={num_symbols})'

            plt.figure(figsize=(8, 5))

            plt.semilogy(plot_data['snr_range_db'], plot_data['ber_direct']['mean'], 'o-', label='SSK baseline', markersize=6)
            plt.fill_between(plot_data['snr_range_db'], plot_data['ber_direct']['lower'], plot_data['ber_direct']['upper'], alpha=0.2)

            plt.semilogy(plot_data['snr_range_db'], plot_data['ber_receiver']['mean'], 's-', label='Legitimate receiver', markersize=6)
            plt.fill_between(plot_data['snr_range_db'], plot_data['ber_receiver']['lower'], plot_data['ber_receiver']['upper'], alpha=0.2)

            plt.semilogy(plot_data['snr_range_db'], plot_data['ber_receiver_double']['mean'], '^-', label='Legitimate, 2 RIS in parallel', markersize=6)
            plt.fill_between(plot_data['snr_range_db'], plot_data['ber_receiver_double']['lower'], plot_data['ber_receiver_double']['upper'], alpha=0.2)

            plt.semilogy(plot_data['snr_range_db'], plot_data['ber_eavesdropper']['mean'], 'x-', label='Eavesdropper', markersize=6)
            plt.fill_between(plot_data['snr_range_db'], plot_data['ber_eavesdropper']['lower'], plot_data['ber_eavesdropper']['upper'], alpha=0.2)

            plt.semilogy(plot_data['snr_range_db'], plot_data['ber_eavesdropper_double']['mean'], 'd-', label='Eavesdropper, 2 RIS in parallel', markersize=6)
            plt.fill_between(plot_data['snr_range_db'], plot_data['ber_eavesdropper_double']['lower'], plot_data['ber_eavesdropper_double']['upper'], alpha=0.2)

            plt.grid(True)
            plt.xlabel('SNR (dB)', fontsize=fontsize)
            plt.ylabel('Bit Error Rate (BER)', fontsize=fontsize)
            plt.tick_params(axis='both', labelsize=fontsize)
            plt.legend(fontsize=fontsize-2, loc='best')
            plt.tight_layout()

            # Create results directory if it doesn't exist
            results_dir = "./ber/pdf"
            os.makedirs(results_dir, exist_ok=True)

            try:
                plt.savefig(f"{results_dir}/{plt_name}.pdf", dpi=300, format='pdf', bbox_inches='tight')
            except RuntimeError as e:
                if "latex could not be found" in str(e):
                    print(f"Warning: LaTeX not available, using default font for {plt_name}.pdf")
                    plt.rcParams['text.usetex'] = False
                    plt.savefig(f"{results_dir}/{plt_name}.pdf", dpi=300, format='pdf', bbox_inches='tight')
                else:
                    raise
            plt.close()
            print(f"Saved {plt_name}.pdf\n\n")

if __name__ == "__main__":
    plot_ber_curves()

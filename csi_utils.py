"""Imperfect-CSI model for the diagonalization scheme.

add_csi_noise: additive complex Gaussian estimation error at a target CSI
SNR (ported from Erika Scaltrito's csi_utils.py). The controller optimizes
P on the noisy estimates; evaluation always uses the true channels.
"""
import numpy as np


def add_csi_noise(matrix: np.ndarray, snr_db: float) -> np.ndarray:
    """Additive complex Gaussian noise scaled so that
    mean(|matrix|^2) / noise_power = 10^(snr_db/10)."""
    signal_power = np.mean(np.abs(matrix) ** 2)
    if signal_power <= 1e-30 or snr_db >= 300:
        return matrix
    noise_power = signal_power / 10 ** (snr_db / 10.0)
    scale = np.sqrt(noise_power / 2.0)
    noise = scale * (np.random.randn(*matrix.shape) +
                     1j * np.random.randn(*matrix.shape))
    return matrix + noise

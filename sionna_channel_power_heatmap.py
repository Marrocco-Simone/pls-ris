"""Plot raw channel-power heatmap from a precomputed Sionna .npz file.

Skips the entire BER pipeline in heatmap.py — just reads the ChannelMatrix
and renders ||H(source, point)||_F^2 (in dB) for one chosen source point
(default: the transmitter).
"""

import argparse
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

from heatmap_situations import ChannelMatrix, situations  # noqa: F401


def find_situation(name: str):
    for s in situations:
        if s['simulation_name'] == name:
            return s
    raise ValueError(f"Situation '{name}' not found")


def plot_power(npz_path: str, source: str = 'T'):
    data = np.load(npz_path, allow_pickle=True)
    cm: ChannelMatrix = data['channel_matrix'][0]

    meta = cm.metadata
    sim_name = cm.situation_name
    situation = find_situation(sim_name)

    res = meta['resolution']
    gw = meta['grid_width']
    gh = meta['grid_height']
    width = meta['width']
    height = meta['height']

    if source == 'T':
        src_point = situation['transmitter']
    elif source.startswith('P'):
        src_point = situation['ris_points'][int(source[1:]) - 1]
    elif source.startswith('R'):
        src_point = situation['receivers'][int(source[1:]) - 1]
    else:
        raise ValueError(f"Unknown source '{source}'")

    grid = np.full((gh, gw), np.nan)
    src_key = cm._point_to_key(src_point)
    dests = cm.data.get(src_key, {})
    for dest_key, H in dests.items():
        dx, dy = dest_key
        gx = int(round(dx / res))
        gy = int(round(dy / res))
        if 0 <= gx < gw and 0 <= gy < gh:
            # grid[gy, gx] = np.linalg.norm(H, 'fro') ** 2
            grid[gy, gx] = np.abs(np.sum(H[0])) ** 2

    power_db = 10 * np.log10(grid + 1e-30)

    finite = power_db[np.isfinite(power_db)]
    vmin, vmax = np.percentile(finite, [2, 98]) if finite.size else (None, None)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(power_db, extent=(0, width, 0, height), origin='lower',
                   cmap='viridis', interpolation='nearest',
                   vmin=vmin, vmax=vmax)
    ax.plot(src_point['x'], src_point['y'], 'wo', markeredgecolor='k',
            markersize=8, label=source)
    for b in situation['buildings']:
        ax.plot([b['x'], b['x']+b['width'], b['x']+b['width'], b['x'], b['x']],
                [b['y'], b['y'], b['y']+b['height'], b['y']+b['height'], b['y']],
                'r-', linewidth=2)
    plt.colorbar(im, ax=ax, label='Channel power |H|_F^2 (dB)')
    ax.set_title(f'{sim_name}  —  source {source}  ({len(dests)} dests)')
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
    ax.legend()
    plt.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('npz', nargs='?',
                   help='Path to sionna_channels_*.npz (or a glob)')
    p.add_argument('--source', default='T',
                   help="Source label: T, P1, P2, ... (default: T)")
    args = p.parse_args()

    if args.npz is None:
        candidates = sorted(glob.glob(
            'heatmap/channel_matrices_*/sionna_channels_*.npz'))
        if not candidates:
            raise SystemExit('No Sionna .npz files found under heatmap/')
        path = candidates[0]
        print(f'Using {path}')
    else:
        path = args.npz
    if not os.path.exists(path):
        raise SystemExit(f'Not found: {path}')
    plot_power(path, source=args.source)


if __name__ == '__main__':
    main()

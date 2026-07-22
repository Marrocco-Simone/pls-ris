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

from heatmap_situations import ChannelMatrix, Situation, situations
from sionna_utils import cos_incidence, resolve_ris_yaw


def configure_latex():
    try:
        plt.rcParams['text.usetex'] = True
        plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
        plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    except Exception:
        plt.rcParams['text.usetex'] = False


def find_situation(name: str) -> Situation:
    for s in situations:
        if s['simulation_name'] == name:
            return s
    raise ValueError(f"Situation '{name}' not found")


def _resolve_source_point(situation: Situation, source: str):
    if source == 'T':
        return situation['transmitter']
    if source.startswith('P'):
        return situation['ris_points'][int(source[1:]) - 1]
    if source.startswith('R'):
        return situation['receivers'][int(source[1:]) - 1]
    raise ValueError(f"Unknown source '{source}'")


def render_power_heatmap(
    channel_matrix: ChannelMatrix,
    situation: Situation,
    source: str = 'T',
    save_path: str | None = None,
    title: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render channel power from `source` over the grid.

    If `save_path` is given, save as PDF and close the figure; otherwise show().
    """
    meta = channel_matrix.metadata
    sim_name = channel_matrix.situation_name

    res = meta['resolution']
    gw = int(situation['width'] / res)
    gh = int(situation['height'] / res)
    width = situation['width']
    height = situation['height']

    src_point = _resolve_source_point(situation, source)

    src_yaw: float | None = None
    if source.startswith('P') and situation.get('ris_orientations') is not None:
        ris_index = int(source[1:]) - 1
        src_yaw = resolve_ris_yaw(
            situation, ris_index, src_point,
            situation['transmitter'], situation['receivers'],
        )

    grid = np.full((gh, gw), np.nan)
    src_key = channel_matrix._point_to_key(src_point)
    dests = channel_matrix.data.get(src_key, {})
    for dest_key, H in dests.items():
        dx, dy = dest_key
        gx = int(round(dx / res))
        gy = int(round(dy / res))
        if 0 <= gx < gw and 0 <= gy < gh:
            power = np.abs(np.sum(H[0])) ** 2
            if src_yaw is not None:
                c = max(cos_incidence(src_point, {'x': dx, 'y': dy}, src_yaw), 0.0)
                power *= c ** 3
            grid[gy, gx] = power if power > 1e-30 else np.nan

    with np.errstate(divide='ignore', invalid='ignore'):
        power_db = 10 * np.log10(grid)

    finite = power_db[np.isfinite(power_db)]
    auto_vmin, auto_vmax = np.percentile(finite, [2, 98]) if finite.size else (None, None)
    vmin = auto_vmin if vmin is None else vmin
    vmax = auto_vmax if vmax is None else vmax

    configure_latex()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(power_db, extent=(0, width, 0, height), origin='lower',
                   cmap='viridis', interpolation='nearest',
                   vmin=vmin, vmax=vmax)
    ax.plot(src_point['x'], src_point['y'], 'wo', markeredgecolor='k',
            markersize=8)
    ax.annotate(source, xy=(src_point['x'], src_point['y']),
                xytext=(6, 6), textcoords='offset points',
                color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.4, lw=0))
    for b in situation['buildings']:
        ax.plot([b['x'], b['x']+b['width'], b['x']+b['width'], b['x'], b['x']],
                [b['y'], b['y'], b['y']+b['height'], b['y']+b['height'], b['y']],
                'r-', linewidth=2)
    plt.colorbar(im, ax=ax, label=r'$\left|\sum_j H_{0,j}\right|^2$ (dB)')
    ax.set_title(title if title is not None
                 else f'{sim_name}  —  source {source}  ({len(dests)} dests)',
                 fontsize=11)
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
    plt.tight_layout()

    try:
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, format='pdf', bbox_inches='tight')
            plt.close(fig)
            print(f"Saved {save_path}")
        else:
            plt.show()
    except RuntimeError as e:
        if "latex could not be found" in str(e):
            print(f"Warning: LaTeX rendering failed, retrying with default font")
            plt.close(fig)
            plt.rcParams['text.usetex'] = False
            render_power_heatmap(channel_matrix, situation, source=source,
                                 save_path=save_path, title=title,
                                 vmin=vmin, vmax=vmax)
            return
        raise


def plot_power(npz_path: str, source: str = 'T'):
    data = np.load(npz_path, allow_pickle=True)
    cm: ChannelMatrix = data['channel_matrix'][0]
    situation = find_situation(cm.situation_name)
    render_power_heatmap(cm, situation, source=source)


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

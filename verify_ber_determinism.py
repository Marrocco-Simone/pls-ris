"""Verify that grid-point BER values under a deterministic RIS configuration are
structural (one draw of P) rather than averaged over randomness.

With a frozen P (max_gain / max_gain_fair beamforming, or 1-bit repair on the
single-RIS scenario) each cell's effective channel is fixed, so its BER is the
mean of K deterministic per-antenna outcomes: for K=4 (2 bits/symbol) the only
possible noise-free values are multiples of 1/8, including values above 0.5
that random guessing can never produce systematically. With a per-symbol random
P, non-receiver cells must instead concentrate in a tight binomial band around
0.500 (std ~ sqrt(.25/(2*num_symbols))).

For every requested results folder and scenario this script prints the most
common BER values of the 'BER path loss active' grid with their percentages,
plus the mass sitting on the 1/8 grid away from the trivial 0.0/0.5 levels.

Usage (on the machine holding the data npz):
    python verify_ber_determinism.py
    python verify_ber_determinism.py --tags '' _bf_max_gain _q1repair
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from comparison_utils import add_common_args, results_folder, data_file, resolve_scenarios
from heatmap_utils import line_intersects_building

DEFAULT_TAGS = ['', '_bf_max_gain', '_bf_max_gain_fair',
                '_q1repair', '_q2repair', '_q4repair',
                '_q1round', '_q2round', '_q4round']
EIGHTHS = np.arange(0, 9) / 8.0
NONTRIVIAL = np.array([1, 2, 3, 5, 6, 7]) / 8.0   # 1/8 grid minus 0, 0.5 (and 1)
TOL = 0.01


def analyze_grid(vals: np.ndarray, num_symbols: int) -> str:
    n = vals.size
    counts = Counter(np.round(vals, 3))
    top = counts.most_common(10)
    lines = ['    top BER values: ' + ', '.join(
        f'{v:.3f} ({100 * c / n:.1f}%)' for v, c in top)]

    dist_eighth = np.min(np.abs(vals[:, None] - EIGHTHS[None, :]), axis=1)
    dist_nontrivial = np.min(np.abs(vals[:, None] - NONTRIVIAL[None, :]), axis=1)
    band = 3 * np.sqrt(0.25 / (2 * num_symbols))   # 3-sigma guessing band around 0.5
    lines.append(
        f'    on 1/8 grid (+-{TOL}): {100 * np.mean(dist_eighth < TOL):.1f}%   '
        f'on NON-trivial eighths (.125/.25/.375/.625/...): '
        f'{100 * np.mean(dist_nontrivial < TOL):.1f}%   '
        f'above 0.5+3sigma: {100 * np.mean(vals > 0.5 + band):.1f}%   '
        f'in guessing band 0.5+-3sigma: {100 * np.mean(np.abs(vals - 0.5) < band):.1f}%')
    return '\n'.join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--tags', nargs='*', default=DEFAULT_TAGS,
                   help="Results-folder tags to analyze ('' = random baseline).")
    args = p.parse_args()

    scenarios = resolve_scenarios(args)
    for tag in args.tags:
        folder = results_folder(args, tag)
        label = tag if tag else '(random baseline)'
        print(f'\n========== {label}  ->  {folder.name} ==========')
        for sname in scenarios:
            npz = data_file(folder, sname, args.K, args.N)
            if not npz.exists():
                print(f'  [{sname}] missing ({npz})')
                continue
            bh = np.load(npz, allow_pickle=True)['ber_heatmap'][0]
            grid = np.asarray(bh.stat_grids['BER path loss active'].grid, dtype=float)
            # keep only NLOS cells: LOS-to-T cells use the direct-path detector
            # (with the reflection as interference), a different mechanism entirely
            res, T, buildings = float(bh.resolution), bh.points['T'], bh.buildings
            nlos = np.zeros_like(grid, dtype=bool)
            for gy in range(grid.shape[0]):
                for gx in range(grid.shape[1]):
                    if not np.isfinite(grid[gy, gx]):
                        continue
                    cell = {'x': gx * res, 'y': gy * res}
                    nlos[gy, gx] = line_intersects_building(buildings, T, cell)
            vals = grid[nlos]
            n_los = int(np.isfinite(grid).sum()) - vals.size
            print(f'  [{sname}] {vals.size} NLOS cells ({n_los} LOS cells excluded)')
            print(analyze_grid(vals, args.num_symbols))


if __name__ == '__main__':
    main()

"""Beamforming bar-graph comparison from heatmap.py outputs.

Compares, at fixed K/N/max_depth, the three ways heatmap.py can pick the
null-space coefficient vector a (see heatmap.py --beamforming):

    random         Gaussian a per symbol — the PLS-enabling choice
                   (per-symbol randomness is the security mechanism)
    max gain       deterministic a maximizing the summed receiver gain
    max gain fair  deterministic a maximizing the minimum receiver gain
                   (Erika Scaltrito's thesis sec. 3.2.1)

The deterministic methods destroy the multiplicative randomness, so they
characterize best-case SNR only — the SNR gap vs "random" is the price of
the security.

For every scenario it renders one 2x2 grouped-bar figure (SNR active/product,
BER active/product; x = receivers, one bar per method) and a tables.md.
It only READS the result .npz written by heatmap.py — run
generate_beamforming_comparison.sh first.

Usage:
    python beamforming_comparison.py --K 4 --N 36 --max_depth 5 --Pt_dbm 30
"""
import argparse
from pathlib import Path
from typing import List, Tuple

from comparison_utils import add_common_args, collect_and_render


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--out_dir', default='beamforming_comparison_figures',
                   help='Where PDFs go (PNGs go to <out_dir>-png).')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # The case tags below supply the beamforming folder tag; the base
    # --beamforming arg from add_common_args must stay neutral.
    args.beamforming = 'random'
    cases: List[Tuple[str, str]] = [
        ('random', ''),
        ('max gain', '_bf_max_gain'),
        ('max gain fair', '_bf_max_gain_fair'),
    ]
    cfg_tag = (f'K={args.K}, N={args.N}, max_depth={args.max_depth}, '
               f'Pt={args.Pt_dbm:.0f} dBm, num_symbols={args.num_symbols}')
    collect_and_render(args, cases, cfg_tag, Path(args.out_dir),
                       'beamforming comparison', 'Beamforming comparison tables')


if __name__ == '__main__':
    main()

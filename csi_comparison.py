"""Imperfect-CSI bar-graph comparison from heatmap.py outputs.

Compares, at fixed K/N/max_depth, perfect CSI against imperfect CSI at one
or more estimation SNRs (see heatmap.py --csi_snr_db: the controller
computes P from noisy G and H, the grid evaluation uses the true channels).

For every scenario it renders one 2x2 grouped-bar figure (SNR active/product,
BER active/product; x = receivers, one bar per CSI case) and a tables.md.
It only READS the result .npz written by heatmap.py — run
generate_csi_comparison.sh first.

Usage:
    python csi_comparison.py --K 4 --N 36 --max_depth 5 --Pt_dbm 30 --csi_snr_db 50 30 10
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
    p.add_argument('--csi_snr_db', type=float, nargs='+', required=True,
                   help='CSI estimation SNR(s) in dB of the imperfect-CSI runs.')
    p.add_argument('--out_dir', default='csi_comparison_figures',
                   help='Where PDFs go (PNGs go to <out_dir>-png).')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cases: List[Tuple[str, str]] = [('perfect CSI', '')]
    for snr in sorted(args.csi_snr_db, reverse=True):
        cases.append((f'CSI {int(snr)} dB', f'_csi{int(snr)}dB'))
    cfg_tag = (f'K={args.K}, N={args.N}, max_depth={args.max_depth}, '
               f'Pt={args.Pt_dbm:.0f} dBm, num_symbols={args.num_symbols}')
    collect_and_render(args, cases, cfg_tag, Path(args.out_dir),
                       'CSI comparison', 'Imperfect-CSI comparison tables')


if __name__ == '__main__':
    main()

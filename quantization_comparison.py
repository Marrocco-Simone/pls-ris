"""Phase-quantization bar-graph comparison from heatmap.py outputs.

Compares, at fixed K/N/max_depth, the three ways the RIS phases can satisfy
a b-bit hardware codebook (see heatmap.py --phase_bits/--quant_mode and the
standalone verification in phase_quantization.py):

    continuous   no quantization (baseline)
    round        phases of the optimized p snapped to the codebook
                 (leaves the null space -> off-diagonal leakage)
    repair       rounded phases kept fixed, real per-element amplitudes
                 re-solved inside the null space (exact diagonalization;
                 needs amplitude control and N > 2*J*K*(K-1))

For every scenario it renders one 2x2 grouped-bar figure (SNR active/product,
BER active/product; x = receivers, one bar per case) and a tables.md.
It only READS the result .npz written by heatmap.py — run
generate_quantization_comparison.sh first.

Usage:
    python quantization_comparison.py --K 4 --N 144 --max_depth 5 --Pt_dbm 30 --phase_bits 1 2 4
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
    p.add_argument('--phase_bits', type=int, nargs='+', default=[1],
                   help='Codebook size(s) (2^bits) used for the quantized cases.')
    p.add_argument('--out_dir', default='quantization_comparison_figures',
                   help='Where the PDFs and tables.md go.')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cases: List[Tuple[str, str]] = [('continuous', '')]
    for b in sorted(args.phase_bits):
        cases.append((f'{b}-bit repair', f'_q{b}repair'))
    for b in sorted(args.phase_bits):
        cases.append((f'{b}-bit round', f'_q{b}round'))
    cfg_tag = (f'K={args.K}, N={args.N}, max_depth={args.max_depth}, '
               f'Pt={args.Pt_dbm:.0f} dBm, num_symbols={args.num_symbols}, '
               f'phase bits={sorted(args.phase_bits)}')
    collect_and_render(args, cases, cfg_tag, Path(args.out_dir),
                       'quantization comparison',
                       'Phase-quantization comparison tables')


if __name__ == '__main__':
    main()

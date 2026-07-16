"""Shared machinery for the bar-graph comparison aggregators
(csi_comparison.py, quantization_comparison.py).

These scripts compare, at fixed K/N/max_depth, several heatmap.py runs that
differ only in one results-folder tag (CSI mode, quantization mode, ...).
For every scenario they render one 2x2 figure (SNR active/product, BER
active/product) with grouped bars: x = receivers, one bar per case; plus a
tables.md. Values are read at the receiver points of the per-scenario result
.npz written by heatmap.py; nothing is re-simulated.

heatmap.py pickles its HeatmapGenerator/Grid under module '__main__', so
lightweight stub classes are registered here to unpickle WITHOUT importing
heatmap.py (which would pull in PyQt6 / Sionna).
"""
import argparse
import gc
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import __main__

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


class Grid:
    """Stub mirroring heatmap.Grid so pickled results load without heatmap.py."""
    pass


class HeatmapGenerator:
    """Stub mirroring heatmap.HeatmapGenerator (see Grid)."""
    pass


__main__.HeatmapGenerator = HeatmapGenerator
__main__.Grid = Grid


STOCHASTIC = -1  # --max_depth -1 selects the stochastic channel model folders
METRICS = ('snr_active', 'snr_product', 'ber_active', 'ber_product',
           'diag_active', 'diag_product')
GRID_KEYS = {
    'snr_active': 'SNR path loss active',
    'snr_product': 'SNR path loss product',
    'ber_active': 'BER path loss active',
    'ber_product': 'BER path loss product',
    'diag_active': 'Diagonality path loss active',
    'diag_product': 'Diagonality path loss product',
}
PANELS = (
    ('snr_active', 'SNR (path-loss active)', 'SNR [dB]'),
    ('snr_product', 'SNR (path-loss product)', 'SNR [dB]'),
    ('ber_active', 'BER (path-loss active)', 'BER'),
    ('ber_product', 'BER (path-loss product)', 'BER'),
    ('diag_active', 'Diagonality (path-loss active)', 'diag / total power'),
    ('diag_product', 'Diagonality (path-loss product)', 'diag / total power'),
)


def results_folder(args: argparse.Namespace, extra_tag: str) -> Path:
    """Mirror heatmap.compute_results_folders for the given case tag."""
    prefix = 'stochastic' if args.max_depth == STOCHASTIC else 'sionna'
    sionna_tag = ('' if args.max_depth == STOCHASTIC
                  else f'_depth{args.max_depth}_los{args.los}')
    noise_tag = ('_noise_floor' if args.use_noise_floor
                 else f'_fixed_snr{args.snr_db}dB')
    bf_tag = '' if args.beamforming == 'random' else f'_bf_{args.beamforming}'
    return (Path(args.heatmap_dir) /
            f'{prefix}_K{args.K}_N{args.N}{sionna_tag}_symbols{args.num_symbols}'
            f'_eta{int(args.eta * 100)}_Pt{int(args.Pt_dbm)}dBm{noise_tag}'
            f'{bf_tag}{extra_tag}')


def data_file(folder: Path, sname: str, K: int, N: int) -> Path:
    return folder / 'data' / f'{sname} (K = {K}, N = {N}).npz'


def receiver_values(npz_path: Path) -> Dict[str, Dict[str, float]]:
    """Per-receiver metric values read from a heatmap result npz."""
    data = np.load(npz_path, allow_pickle=True)
    if 'ber_heatmap' not in data:
        return {}
    bh = data['ber_heatmap'][0]
    res = float(bh.resolution)
    grids = bh.stat_grids
    out: Dict[str, Dict[str, float]] = {}
    for label, pt in bh.points.items():
        if not str(label).startswith('R'):
            continue
        gy = int(round(pt['y'] / res))
        gx = int(round(pt['x'] / res))
        vals: Dict[str, float] = {}
        for m in METRICS:
            grid_obj = grids.get(GRID_KEYS[m])
            if grid_obj is None:
                vals[m] = np.nan
                continue
            arr = np.asarray(grid_obj.grid)
            vals[m] = (float(arr[gy, gx])
                       if 0 <= gy < arr.shape[0] and 0 <= gx < arr.shape[1]
                       else np.nan)
        out[str(label)] = vals
    del bh, data
    gc.collect()
    return out


def save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir.parent / f'{out_dir.name}-png'
    png_dir.mkdir(parents=True, exist_ok=True)
    for ext, d in (('pdf', out_dir), ('png', png_dir)):
        outfile = d / f'{stem}.{ext}'
        fig.savefig(outfile, format=ext, bbox_inches='tight', dpi=140)
        print(f'Saved {outfile}', flush=True)


def render_bar_figure(sname: str, cases: List[Tuple[str, str]],
                      by_case: Dict[str, Dict[str, Dict[str, float]]],
                      cfg_tag: str, out_dir: Path, stem_suffix: str) -> None:
    """2x2 grouped-bar figure: x = receivers, one bar per case."""
    receivers = sorted({r for vals in by_case.values() for r in vals})
    if not receivers:
        print(f'  [{sname}] no data found — skipping figure', flush=True)
        return

    x = np.arange(len(receivers), dtype=float)
    n_cases = len(cases)
    width = 0.8 / n_cases
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    n_rows = (len(PANELS) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4.5 * n_rows))
    fig.suptitle(f'{sname} — {stem_suffix}\n{cfg_tag}', fontsize=10)
    flat = axes.flatten()

    for ax, (metric, title, ylabel) in zip(flat, PANELS):
        for ci, (case_label, _) in enumerate(cases):
            vals = by_case.get(case_label, {})
            ys = [vals.get(r, {}).get(metric, np.nan) for r in receivers]
            ax.bar(x + (ci - (n_cases - 1) / 2) * width, ys, width,
                   color=colors[ci], label=case_label)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(receivers)
        ax.grid(alpha=0.3, axis='y')
        if metric.startswith('ber'):
            ax.set_ylim(0, 0.55)
        elif metric.startswith('diag'):
            ax.set_ylim(0, 1.05)
    flat[0].legend(fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, f'{sname.replace(" ", "_")} - {stem_suffix}')
    plt.close(fig)


def write_table(records: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                cases: List[Tuple[str, str]], cfg_tag: str, out_dir: Path,
                title: str) -> None:
    """Per-scenario markdown tables (rows = case, cols = receivers)."""
    def cell(v: float, fmt: str) -> str:
        return '  --  ' if (v is None or np.isnan(v)) else f'{v:{fmt}}'

    lines: List[str] = [f'# {title}', '', cfg_tag, '']
    metric_fmt = (('snr_active', 'SNR active [dB]', '7.1f'),
                  ('ber_active', 'BER active', '6.3f'),
                  ('diag_active', 'Diagonality active (diag/total power)', '6.3f'),
                  ('snr_product', 'SNR product [dB]', '7.1f'),
                  ('ber_product', 'BER product', '6.3f'),
                  ('diag_product', 'Diagonality product (diag/total power)', '6.3f'))
    for sname, by_case in records.items():
        receivers = sorted({r for vals in by_case.values() for r in vals})
        if not receivers:
            continue
        lines.append(f'## {sname}')
        lines.append('')
        hdr = ' | '.join(receivers)
        for metric, label, fmt in metric_fmt:
            lines.append(f'### {label}')
            lines.append(f'| case | {hdr} |')
            lines.append('|' + '---|' * (len(receivers) + 1))
            for case_label, _ in cases:
                row = ' | '.join(
                    cell(by_case.get(case_label, {}).get(r, {}).get(metric, np.nan), fmt)
                    for r in receivers)
                lines.append(f'| {case_label} | {row} |')
            lines.append('')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'tables.md'
    path.write_text('\n'.join(lines))
    print(f'Saved {path}', flush=True)


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--heatmap_dir', default='heatmap',
                   help='Root holding the stochastic_*/sionna_* result folders.')
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--N', type=int, default=36)
    p.add_argument('--max_depth', type=int, default=5,
                   help='Ray-tracing max_depth of the channels used '
                        '(-1 = stochastic model).')
    p.add_argument('--Pt_dbm', type=float, default=30.0)
    p.add_argument('--num_symbols', type=int, default=10000)
    p.add_argument('--eta', type=float, default=0.9)
    p.add_argument('--snr_db', type=int, default=10,
                   help='Only used to build the folder name with --no_noise_floor.')
    p.add_argument('--no_noise_floor', dest='use_noise_floor', action='store_false')
    p.set_defaults(use_noise_floor=True)
    p.add_argument('--los', dest='los', action='store_true')
    p.add_argument('--no_los', dest='los', action='store_false')
    p.set_defaults(los=True)
    p.add_argument('--beamforming', default='random',
                   choices=['random', 'max_gain', 'max_gain_fair'])
    p.add_argument('--scenarios', nargs='+', default=None,
                   help='Restrict to these simulation_name values (default: all '
                        'calculate=True scenarios in heatmap_situations).')


def resolve_scenarios(args: argparse.Namespace) -> List[str]:
    if args.scenarios:
        return list(args.scenarios)
    from heatmap_situations import situations
    return [s['simulation_name'] for s in situations if s.get('calculate', False)]


def collect_and_render(args: argparse.Namespace, cases: List[Tuple[str, str]],
                       cfg_tag: str, out_dir: Path, stem_suffix: str,
                       table_title: str) -> None:
    targets = resolve_scenarios(args)
    if not targets:
        print('No scenarios to process (none calculate=True and no --scenarios).')
        return
    print(f'Scenarios: {targets}')
    print(f'Cases: {[c for c, _ in cases]}')

    # records[scenario][case_label][receiver] = {metric: value}
    records: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for sname in targets:
        records[sname] = {}
        for case_label, tag in cases:
            npz = data_file(results_folder(args, tag), sname, args.K, args.N)
            if not npz.exists():
                print(f'  [{sname}] {case_label}: missing ({npz})', flush=True)
                continue
            try:
                records[sname][case_label] = receiver_values(npz)
            except Exception as e:  # corrupt/partial npz shouldn't kill the run
                print(f'  [{sname}] {case_label}: load failed '
                      f'({type(e).__name__}: {e})', flush=True)
                continue
            summary = ', '.join(
                f'{r}: BER_act={v["ber_active"]:.3f}'
                for r, v in sorted(records[sname][case_label].items()))
            print(f'  [{sname}] {case_label}: {summary}', flush=True)

        render_bar_figure(sname, cases, records[sname], cfg_tag,
                          out_dir, stem_suffix)

    write_table(records, cases, cfg_tag, out_dir, table_title)
    print('Done.')



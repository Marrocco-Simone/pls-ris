"""Full-RIS (non-fluid) receiver figures from heatmap.py outputs.

Reads the per-scenario result .npz files written by heatmap.py (the
`stochastic_*` and `sionna_*` folders under `heatmap/`), pulls the BER and SNR
sampled at each receiver point, averages over receivers, and renders the same
2x2 "full RIS" figure the fluid_ris sweep produces
(fluid_ris/figures/<scenario> - full RIS.pdf):

    SNR (active) | SNR (product)
    BER (active) | BER (product)

x-axis = number of RIS elements N (label "N/N", since the whole RIS is active),
one line per ray-tracing max_depth, plus the stochastic channel model. Values
are the mean over the scenario's receivers.

This only READS existing npz — it never re-runs a simulation. heatmap.py pickles
its HeatmapGenerator/Grid objects under module '__main__', so we register
lightweight stub classes here to unpickle them WITHOUT importing heatmap.py
(which would pull in PyQt6 / Sionna). Only stat_grids/points/resolution are read.

Usage:
    python full_ris_sweep.py
    python full_ris_sweep.py --N 36 144 324 576 1296 --depths 1 3 5
    python full_ris_sweep.py --scenarios "RISs in parallel v2 small"
"""
import argparse
import gc
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import __main__

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


class Grid:
    """Stub mirroring heatmap.Grid so the pickled result objects load without
    importing heatmap.py. Pickle reconstructs via __new__ + __dict__, so an
    empty class with the right name suffices; we only read the .grid ndarray."""
    pass


class HeatmapGenerator:
    """Stub mirroring heatmap.HeatmapGenerator (see Grid). We only read
    .stat_grids, .points and .resolution off the reconstructed instance."""
    pass


# heatmap.py runs as a script, so its instances pickle under module '__main__'.
# Make both class names resolve there no matter how this file is launched.
__main__.HeatmapGenerator = HeatmapGenerator
__main__.Grid = Grid


STOCHASTIC = -1  # internal sentinel for the stochastic (non-ray-traced) model
METRICS = ('snr_active', 'snr_product', 'ber_active', 'ber_product')
GRID_KEYS = {
    'snr_active': 'SNR path loss active',
    'snr_product': 'SNR path loss product',
    'ber_active': 'BER path loss active',
    'ber_product': 'BER path loss product',
}
PANELS = (
    ('snr_active', 'SNR (path-loss active)', 'SNR [dB]'),
    ('snr_product', 'SNR (path-loss product)', 'SNR [dB]'),
    ('ber_active', 'BER (path-loss active)', 'BER'),
    ('ber_product', 'BER (path-loss product)', 'BER'),
)


def depth_label(d: int) -> str:
    return 'stochastic' if d < 0 else f'depth={d}'


def config_label(N: int) -> str:
    return f'{N}/{N}'


def staggered(labels: List[str]) -> List[str]:
    """Alternate tick labels low/high so a dense N axis doesn't overlap."""
    return [lbl if i % 2 == 0 else '\n' + lbl for i, lbl in enumerate(labels)]


def results_folder(heatmap_dir: str, depth: int, K: int, N: int, los: bool,
                   num_symbols: int, eta: float, Pt_dbm: float,
                   use_noise_floor: bool, snr_db: int) -> Path:
    """Mirror heatmap.compute_results_folders for the random-beamforming case."""
    prefix = 'stochastic' if depth == STOCHASTIC else 'sionna'
    sionna_tag = '' if depth == STOCHASTIC else f'_depth{depth}_los{los}'
    noise_tag = '_noise_floor' if use_noise_floor else f'_fixed_snr{snr_db}dB'
    return (Path(heatmap_dir) /
            f'{prefix}_K{K}_N{N}{sionna_tag}_symbols{num_symbols}'
            f'_eta{int(eta * 100)}_Pt{int(Pt_dbm)}dBm{noise_tag}')


def data_file(folder: Path, sname: str, K: int, N: int) -> Path:
    return folder / 'data' / f'{sname} (K = {K}, N = {N}).npz'


def receiver_means(npz_path: Path) -> Dict[str, float]:
    """Mean over receivers of each metric, read from a heatmap result npz."""
    data = np.load(npz_path, allow_pickle=True)
    if 'ber_heatmap' not in data:
        return {m: np.nan for m in METRICS}
    bh = data['ber_heatmap'][0]
    res = float(bh.resolution)
    grids = bh.stat_grids
    per_metric: Dict[str, List[float]] = {m: [] for m in METRICS}
    for label, pt in bh.points.items():
        if not str(label).startswith('R'):
            continue
        # heatmap.py stores each receiver's value at grid index round(meters/res)
        # (the grid cell whose centre coincides with the receiver point).
        gy = int(round(pt['y'] / res))
        gx = int(round(pt['x'] / res))
        for m in METRICS:
            grid_obj = grids.get(GRID_KEYS[m])
            if grid_obj is None:
                continue
            arr = np.asarray(grid_obj.grid)
            if 0 <= gy < arr.shape[0] and 0 <= gx < arr.shape[1]:
                per_metric[m].append(float(arr[gy, gx]))
    del bh, data
    gc.collect()
    out: Dict[str, float] = {}
    for m in METRICS:
        vals = [v for v in per_metric[m] if not np.isnan(v)]
        out[m] = float(np.mean(vals)) if vals else np.nan
    return out


def save_fig(fig, out_dir: Path, stem: str) -> None:
    """Write the PDF to out_dir and the PNG to a sibling '<out_dir>-png' folder,
    matching fluid_ris._save_fig."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir.parent / f'{out_dir.name}-png'
    png_dir.mkdir(parents=True, exist_ok=True)
    for ext, d in (('pdf', out_dir), ('png', png_dir)):
        outfile = d / f'{stem}.{ext}'
        fig.savefig(outfile, format=ext, bbox_inches='tight', dpi=140)
        print(f'Saved {outfile}', flush=True)


def render_full_ris_figure(sname: str,
                           by_depth: Dict[int, Dict[int, Dict[str, float]]],
                           depths: List[int], N_values: List[int],
                           depth_colors: dict, cfg_tag: str,
                           out_dir: Path) -> None:
    """2x2 SNR/BER vs N figure (one line per depth), matching the fluid-RIS
    '<scenario> - full RIS' figure layout."""
    def has(d: int, N: int) -> bool:
        recs = by_depth.get(d, {}).get(N, {})
        return any(not np.isnan(recs.get(m, np.nan)) for m in METRICS)

    present_N = [N for N in N_values if any(has(d, N) for d in depths)]
    if not present_N:
        print(f'  [{sname}] no data found — skipping figure', flush=True)
        return
    drawn_depths = [d for d in depths if any(has(d, N) for N in present_N)]

    x_pos = list(range(len(present_N)))
    tick_labels = [config_label(N) for N in present_N]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f'Full-RIS sweep — {sname} - full RIS\n{cfg_tag}\n'
                 f'(x: n_active/n_total (full RIS only); colour=max_depth; '
                 f'mean over receivers)', fontsize=10)
    flat = axes.flatten()

    for d in drawn_depths:
        recs = by_depth.get(d, {})
        c = depth_colors[d]
        for ax, (metric, _, _) in zip(flat, PANELS):
            ys = [recs.get(N, {}).get(metric, np.nan) for N in present_N]
            ax.plot(x_pos, ys, marker='o', color=c)

    for ax, (_, title, ylabel) in zip(flat, PANELS):
        ax.set_title(title)
        ax.set_xlabel('config')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(staggered(tick_labels), fontsize=8)
        ax.grid(alpha=0.3)
    flat[2].set_ylim(0, 0.55)  # BER active
    flat[3].set_ylim(0, 0.55)  # BER product

    handles = [Line2D([0], [0], color=depth_colors[d], marker='o',
                      label=depth_label(d)) for d in drawn_depths]
    flat[3].legend(handles=handles, fontsize=8, loc='lower right')

    plt.tight_layout()
    save_fig(fig, out_dir, f'{sname.replace(" ", "_")} - full RIS')
    plt.close(fig)


def write_table(records: Dict[str, Dict[int, Dict[int, Dict[str, float]]]],
                depths: List[int], N_values: List[int], cfg_tag: str,
                out_dir: Path) -> None:
    """Per-scenario markdown tables (rows = depth, cols = N) for each metric."""
    def cell(v: float, fmt: str) -> str:
        return '  --  ' if (v is None or np.isnan(v)) else f'{v:{fmt}}'

    lines: List[str] = ['# Full-RIS sweep tables', '', cfg_tag, '']
    metric_fmt = (('snr_active', 'SNR active [dB]', '7.1f'),
                  ('ber_active', 'BER active', '6.3f'),
                  ('snr_product', 'SNR product [dB]', '7.1f'),
                  ('ber_product', 'BER product', '6.3f'))
    for sname, by_depth in records.items():
        present_N = [N for N in N_values
                     if any(not np.isnan(by_depth.get(d, {}).get(N, {}).get(m, np.nan))
                            for d in depths for m in METRICS)]
        if not present_N:
            continue
        lines.append(f'## {sname}')
        lines.append('')
        hdr = ' | '.join(config_label(N) for N in present_N)
        for metric, label, fmt in metric_fmt:
            lines.append(f'### {label} (mean over receivers)')
            lines.append(f'| depth \\ N | {hdr} |')
            lines.append('|' + '---|' * (len(present_N) + 1))
            for d in depths:
                row = ' | '.join(
                    cell(by_depth.get(d, {}).get(N, {}).get(metric, np.nan), fmt)
                    for N in present_N)
                lines.append(f'| {depth_label(d)} | {row} |')
            lines.append('')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'tables.md'
    path.write_text('\n'.join(lines))
    print(f'Saved {path}', flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--heatmap_dir', default='heatmap',
                   help='Root holding the stochastic_*/sionna_* result folders.')
    p.add_argument('--out_dir', default='full_ris_figures',
                   help='Where PDFs go (PNGs go to <out_dir>-png).')
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--Pt_dbm', type=float, default=30.0)
    p.add_argument('--num_symbols', type=int, default=10000)
    p.add_argument('--eta', type=float, default=0.9)
    p.add_argument('--snr_db', type=int, default=10,
                   help='Only used to build the folder name with --no_noise_floor.')
    p.add_argument('--no_noise_floor', dest='use_noise_floor',
                   action='store_false')
    p.set_defaults(use_noise_floor=True)
    p.add_argument('--los', dest='los', action='store_true')
    p.add_argument('--no_los', dest='los', action='store_false')
    p.set_defaults(los=True)
    p.add_argument('--N', type=int, nargs='+',
                   default=[36, 144, 324, 576, 1296],
                   help='RIS element counts to place on the x-axis.')
    p.add_argument('--depths', type=int, nargs='+', default=[1, 3, 5],
                   help='Ray-tracing max_depth values (stochastic always added).')
    p.add_argument('--no_stochastic', dest='stochastic', action='store_false')
    p.set_defaults(stochastic=True)
    p.add_argument('--scenarios', nargs='+', default=None,
                   help='Restrict to these simulation_name values (default: all '
                        'calculate=True scenarios in heatmap_situations).')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from heatmap_situations import situations
    if args.scenarios:
        targets = list(args.scenarios)
    else:
        targets = [s['simulation_name'] for s in situations
                   if s.get('calculate', False)]
    if not targets:
        print('No scenarios to process (none calculate=True and no --scenarios).')
        return

    depths: List[int] = sorted(args.depths)
    if args.stochastic:
        depths = [STOCHASTIC] + depths
    N_values: List[int] = sorted(args.N)

    cfg_tag = (f'K={args.K}, Pt={args.Pt_dbm:.0f} dBm, '
               f'num_symbols={args.num_symbols}')
    depth_colors = {d: plt.cm.viridis(i / max(1, len(depths) - 1))
                    for i, d in enumerate(depths)}

    print(f'Scenarios: {targets}')
    print(f'depths: {depths} (-1 = stochastic)')
    print(f'N values: {N_values}')

    # records[scenario][depth][N] = {metric: mean over receivers}
    records: Dict[str, Dict[int, Dict[int, Dict[str, float]]]] = {}
    for sname in targets:
        records[sname] = {}
        for d in depths:
            records[sname][d] = {}
            for N in N_values:
                folder = results_folder(
                    args.heatmap_dir, d, args.K, N, args.los, args.num_symbols,
                    args.eta, args.Pt_dbm, args.use_noise_floor, args.snr_db)
                npz = data_file(folder, sname, args.K, N)
                if not npz.exists():
                    print(f'  [{sname}] {depth_label(d)} N={N}: missing '
                          f'({npz})', flush=True)
                    continue
                try:
                    means = receiver_means(npz)
                except Exception as e:  # corrupt/partial npz shouldn't kill the run
                    print(f'  [{sname}] {depth_label(d)} N={N}: load failed '
                          f'({type(e).__name__}: {e})', flush=True)
                    continue
                records[sname][d][N] = means
                print(f'  [{sname}] {depth_label(d)} N={N}: '
                      f'SNR_act={means["snr_active"]:.1f} dB  '
                      f'BER_act={means["ber_active"]:.3f}', flush=True)

        render_full_ris_figure(sname, records[sname], depths, N_values,
                               depth_colors, cfg_tag, Path(args.out_dir))

    write_table(records, depths, N_values, cfg_tag, Path(args.out_dir))
    print('Done.')


if __name__ == '__main__':
    main()

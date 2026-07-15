"""Sweep Sionna max_depth and report what changes at the legitimate receivers.

For every situation marked `calculate: True` in heatmap_situations.situations,
load the matching `channel_matrices_K{K}_N{N}_depth{D}_losTrue/*.npz` for
every depth folder that actually has data, then:

  • run process_point at each receiver to get SNR_active / SNR_product and
    BER_active / BER_product (same math as heatmap.py),
  • probe the chain links T→P_root, P_i→P_j, P_leaf→R for effective rank,
    condition number, and ‖·‖_F²,
  • record the post-diagonalization diagonal magnitudes |diag(G·chain)|
    averaged over a few P realizations.

Outputs: PDFs in `chain_analysis_scripts/figures/sionna_depth/`.

Quick usage:
    python chain_analysis_scripts/sionna_depth_sweep.py
"""

import argparse, copy, os, sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parent))

from _common import (
    configure_heatmap_runtime,
    compute_receiver_metrics,
    chain_diag_magnitudes,
    find_available_depths,
    load_sionna_channel_matrix,
)
from heatmap_situations import situations


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--N', type=int, default=36)
    p.add_argument('--Pt_dbm', type=float, default=60.0)
    p.add_argument('--num_symbols', type=int, default=500,
                   help='per receiver; >=200 is enough for stable means')
    p.add_argument('--out_dir', default=str(THIS_DIR / 'figures' / 'sionna_depth'))
    p.add_argument('--diag_trials', type=int, default=6,
                   help='# random P realizations to average |diag(G·chain)|')
    p.add_argument('--no_compare_orientations', action='store_true',
                   help='Skip the orientation-on-vs-off overlay (faster — runs '
                        'each scenario once instead of twice)')
    p.add_argument('--beamforming', choices=['random', 'max_gain_fair'],
                   default='random',
                   help='Null-space coefficient choice. "random" (default) draws '
                        'a Gaussian per symbol — matches the PLS-friendly heatmap '
                        'behaviour. "max_gain_fair" picks the deterministic a '
                        'maximizing the min per-receiver gain — best-case SNR, no '
                        'PLS guarantee. Run the script twice with different values '
                        'to overlay the two regimes side by side.')
    return p.parse_args()


# orientation-mode helpers ────────────────────────────────────────────
ORIENT_MODES = (
    ('orient_on',  '-',  'o',   'orient ON  (as defined)'),
    ('orient_off', '--', 's',   'orient OFF (no cos atten)'),
)

def situation_for_mode(situation, mode):
    """Return a copy of `situation` adjusted for the given orientation mode."""
    sit = copy.deepcopy(situation)
    if mode == 'orient_off':
        sit.pop('ris_orientations', None)
    return sit


def empty_record():
    return {
        'depth': [], 'snr_active': [], 'snr_product': [],
        'ber_active': [], 'ber_product': [],
        'rank_H': [], 'cond_H': [], 'fro_H': [],
        'min_rank_C': [], 'max_cond_C': [], 'min_fro_C': [],
        'rank_G': [], 'cond_G': [], 'fro_G': [],
        'mean_diag_mag': [],
    }


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_heatmap_runtime(K=args.K, N=args.N, num_symbols=args.num_symbols,
                              Pt_dbm=args.Pt_dbm, beamforming=args.beamforming)

    depths = find_available_depths(K=args.K, N=args.N, los=True)
    if not depths:
        print(f'No channel_matrices_K{args.K}_N{args.N}_depth*_losTrue/'
              f' folders with .npz files found under ./heatmap.')
        return
    print(f'Found Sionna depths: {depths}')
    targets = [s for s in situations if s.get('calculate', False)]
    print(f'Scenarios with calculate=True: {[s["simulation_name"] for s in targets]}')

    # records[scenario][mode][receiver][metric] = list aligned with depths
    records: Dict[str, Dict[str, Dict[str, Dict[str, list]]]] = {}
    scatter_rows = []  # for correlation scatter (orient_on only, to match the maps)

    active_modes = [ORIENT_MODES[0]] if args.no_compare_orientations else list(ORIENT_MODES)

    for situation in targets:
        sname = situation['simulation_name']
        records[sname] = {}
        for mode_key, _ls, _mk, _lbl in active_modes:
            records[sname][mode_key] = {}
            sit = situation_for_mode(situation, mode_key)
            for depth in depths:
                cm = load_sionna_channel_matrix(sit, K=args.K, N=args.N, depth=depth)
                if cm is None:
                    print(f'  [{sname} / {mode_key}] depth={depth}: missing .npz')
                    continue
                print(f'  [{sname} / {mode_key}] depth={depth}: computing receivers...')
                try:
                    metrics, ber_hm, chains = compute_receiver_metrics(sit, cm)
                except Exception as e:
                    print(f'    failed: {e}'); continue

                for r_lbl, m in metrics.items():
                    if r_lbl not in records[sname][mode_key]:
                        records[sname][mode_key][r_lbl] = empty_record()
                    rec = records[sname][mode_key][r_lbl]
                    if 'error' in m:
                        print(f'    {r_lbl}: error: {m["error"]}'); continue
                    rec['depth'].append(depth)
                    rec['snr_active'].append(m['snr_active'])
                    rec['snr_product'].append(m['snr_product'])
                    rec['ber_active'].append(m['ber_active'])
                    rec['ber_product'].append(m['ber_product'])

                    links = chains.get(r_lbl, []) or []
                    H_link = next((l for l in links if l['kind'] == 'H'), None)
                    C_links = [l for l in links if l['kind'] == 'C']
                    G_link = next((l for l in links if l['kind'] == 'G'), None)

                    def get(link, key, default=np.nan):
                        return link['props'][key] if link and link['props'] else default

                    rec['rank_H'].append(get(H_link, 'eff_rank'))
                    rec['cond_H'].append(get(H_link, 'cond'))
                    rec['fro_H'].append(get(H_link, 'frob_sq'))
                    rec['rank_G'].append(get(G_link, 'eff_rank'))
                    rec['cond_G'].append(get(G_link, 'cond'))
                    rec['fro_G'].append(get(G_link, 'frob_sq'))
                    if C_links:
                        rec['min_rank_C'].append(min(c['props']['eff_rank'] for c in C_links))
                        rec['max_cond_C'].append(max(c['props']['cond']     for c in C_links))
                        rec['min_fro_C'].append(min(c['props']['frob_sq']   for c in C_links))
                    else:
                        rec['min_rank_C'].append(np.nan)
                        rec['max_cond_C'].append(np.nan)
                        rec['min_fro_C'].append(np.nan)

                    try:
                        diags = chain_diag_magnitudes(ber_hm, cm, r_lbl, n_trials=args.diag_trials)
                        rec['mean_diag_mag'].append(float(np.mean(diags)) if diags is not None else np.nan)
                    except Exception:
                        rec['mean_diag_mag'].append(np.nan)

                    if mode_key == 'orient_on':
                        scatter_rows.append({
                            'scenario': sname, 'receiver': r_lbl, 'depth': depth,
                            'snr_active': m['snr_active'], 'ber_active': m['ber_active'],
                            'min_rank_C': rec['min_rank_C'][-1],
                            'max_cond_C': rec['max_cond_C'][-1],
                            'rank_H': rec['rank_H'][-1],
                            'cond_H': rec['cond_H'][-1],
                            'mean_diag': rec['mean_diag_mag'][-1],
                        })

    # ── plots: per-scenario panel + cross-scenario correlation ──
    # HeatmapGenerator.__init__ flips text.usetex on and bumps font.size to 22;
    # reset rcParams to matplotlib defaults so our labels render normally.
    plt.rcdefaults()
    plt.rcParams['text.usetex'] = False
    cfg_tag = (f'K={args.K}, N={args.N}, Pt={args.Pt_dbm:.0f} dBm, '
               f'num_symbols={args.num_symbols}, beamforming={args.beamforming}')
    bf_suffix = '' if args.beamforming == 'random' else f'__{args.beamforming}'

    for sname, by_mode in records.items():
        if not by_mode or not any(by_mode.values()):
            continue
        fig, axes = plt.subplots(3, 2, figsize=(13, 13))
        fig.suptitle(f'Sionna depth sweep — {sname}\n{cfg_tag}\n'
                     f'(active path shown; orient OFF = solid, orient ON = dashed)',
                     fontsize=11)
        ax_snr, ax_ber, ax_rkH, ax_rkC, ax_cdC, ax_diag = axes.flatten()
        colors = plt.cm.tab10.colors

        # walk modes in ORIENT_MODES order: orient_on first (solid in legend cycle),
        # orient_off second (dashed). We focus on active path only here to keep
        # the legend readable when overlaying two orientation modes.
        for mode_key, ls, mk, mode_label in active_modes:
            by_r = by_mode.get(mode_key, {})
            for i, (r_lbl, rec) in enumerate(sorted(by_r.items())):
                c = colors[i % len(colors)]
                ax_snr.plot(rec['depth'], rec['snr_active'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} {mode_label}')
                ax_ber.plot(rec['depth'], rec['ber_active'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} {mode_label}')
                ax_rkH.plot(rec['depth'], rec['rank_H'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} rank(H) {mode_label}')
                ax_rkH.plot(rec['depth'], rec['rank_G'], marker=mk, linestyle=ls,
                            color=c, alpha=0.5, label=f'{r_lbl} rank(G) {mode_label}')
                if not all(np.isnan(rec['min_rank_C'])):
                    ax_rkC.plot(rec['depth'], rec['min_rank_C'], marker=mk, linestyle=ls,
                                color=c, label=f'{r_lbl} min rank(C) {mode_label}')
                    ax_cdC.plot(rec['depth'], rec['max_cond_C'], marker=mk, linestyle=ls,
                                color=c, label=f'{r_lbl} max cond(C) {mode_label}')
                ax_diag.plot(rec['depth'], rec['mean_diag_mag'], marker=mk, linestyle=ls,
                             color=c, label=f'{r_lbl} |diag| {mode_label}')

        ax_snr.set_title('SNR at receivers')
        ax_snr.set_xlabel('Sionna max_depth'); ax_snr.set_ylabel('SNR [dB]')
        ax_snr.grid(alpha=0.3); ax_snr.legend(fontsize=7)
        ax_ber.set_title('BER at receivers')
        ax_ber.set_xlabel('Sionna max_depth'); ax_ber.set_ylabel('BER')
        ax_ber.set_ylim(0, 0.55); ax_ber.grid(alpha=0.3); ax_ber.legend(fontsize=7)
        ax_rkH.set_title('rank(H), rank(G)')
        ax_rkH.set_xlabel('Sionna max_depth'); ax_rkH.set_ylabel('effective rank')
        ax_rkH.grid(alpha=0.3); ax_rkH.legend(fontsize=7)
        ax_rkC.set_title('min rank(C) along chain')
        ax_rkC.set_xlabel('Sionna max_depth'); ax_rkC.set_ylabel('min rank(C)')
        ax_rkC.grid(alpha=0.3)
        if ax_rkC.get_legend_handles_labels()[0]:
            ax_rkC.legend(fontsize=7)
        else:
            ax_rkC.text(0.5, 0.5, '(single-RIS scenario:\nno inter-RIS link)',
                        transform=ax_rkC.transAxes, ha='center', va='center', alpha=0.6)
        ax_cdC.set_title('max cond(C) along chain')
        ax_cdC.set_xlabel('Sionna max_depth'); ax_cdC.set_ylabel('max cond(C)')
        ax_cdC.set_yscale('log'); ax_cdC.grid(alpha=0.3, which='both')
        if ax_cdC.get_legend_handles_labels()[0]:
            ax_cdC.legend(fontsize=7)
        else:
            ax_cdC.text(0.5, 0.5, '(single-RIS scenario:\nno inter-RIS link)',
                        transform=ax_cdC.transAxes, ha='center', va='center', alpha=0.6)
        ax_diag.set_title('mean |diag(G·chain)|')
        ax_diag.set_xlabel('Sionna max_depth'); ax_diag.set_ylabel('|α|')
        ax_diag.set_yscale('log'); ax_diag.grid(alpha=0.3, which='both'); ax_diag.legend(fontsize=7)

        plt.tight_layout()
        stem = sname.replace(" ", "_") + bf_suffix
        for ext in ('pdf', 'png'):
            outfile = out_dir / f'{stem}.{ext}'
            plt.savefig(outfile, format=ext, bbox_inches='tight', dpi=140)
            print(f'Saved {outfile}')
        plt.close(fig)

    # ── overall correlation scatter ──
    if scatter_rows:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'Sionna depth sweep — correlations across all (scenario, receiver, depth)\n'
                     f'{cfg_tag}', fontsize=11)
        scen_names = sorted({r['scenario'] for r in scatter_rows})
        scen_color = {s: plt.cm.tab10.colors[i % 10] for i, s in enumerate(scen_names)}

        ax = axes[0, 0]
        for r in scatter_rows:
            if np.isfinite(r['min_rank_C']):
                ax.scatter(r['min_rank_C'], r['snr_active'], color=scen_color[r['scenario']],
                           label=r['scenario'])
        ax.set_xlabel('min rank(C) in chain'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs worst inter-RIS rank')
        ax.grid(alpha=0.3)

        ax = axes[0, 1]
        for r in scatter_rows:
            if np.isfinite(r['max_cond_C']) and r['max_cond_C'] > 0:
                ax.scatter(r['max_cond_C'], r['snr_active'], color=scen_color[r['scenario']],
                           label=r['scenario'])
        ax.set_xlabel('max cond(C) in chain'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs worst inter-RIS conditioning')
        ax.set_xscale('log'); ax.grid(alpha=0.3, which='both')

        ax = axes[1, 0]
        for r in scatter_rows:
            ax.scatter(r['rank_H'], r['snr_active'], color=scen_color[r['scenario']],
                       label=r['scenario'])
        ax.set_xlabel('rank(H)  (T→P_root)'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs rank(H)')
        ax.grid(alpha=0.3)

        ax = axes[1, 1]
        for r in scatter_rows:
            if r['mean_diag'] is not None and np.isfinite(r['mean_diag']) and r['mean_diag'] > 0:
                ax.scatter(r['mean_diag'], r['snr_active'], color=scen_color[r['scenario']],
                           label=r['scenario'])
        ax.set_xlabel('mean |diag(G·chain)|  (single P realization)'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs post-diag mean diagonal magnitude')
        ax.set_xscale('log'); ax.grid(alpha=0.3, which='both')

        # one combined legend (dedup)
        handles, labels = [], []
        for s in scen_names:
            handles.append(plt.Line2D([0], [0], marker='o', linestyle='',
                                      color=scen_color[s], label=s))
            labels.append(s)
        fig.legend(handles=handles, labels=labels, loc='lower center',
                   bbox_to_anchor=(0.5, -0.02), ncol=min(len(scen_names), 3), fontsize=9)
        plt.tight_layout(rect=(0, 0.04, 1, 0.96))
        for ext in ('pdf', 'png'):
            outfile = out_dir / f'correlations{bf_suffix}.{ext}'
            plt.savefig(outfile, format=ext, bbox_inches='tight', dpi=140)
            print(f'Saved {outfile}')
        plt.close(fig)

    print('Done.')


if __name__ == '__main__':
    main()

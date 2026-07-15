"""Sweep the Rice K-factor (`ratio`) of the stochastic channel and report the
same per-receiver SNR / BER / matrix-property summary as the Sionna depth
script. This is meant to be the controlled-environment counterpart: instead
of waiting on Sionna ray-tracing runs at different max_depth, we synthesize
channels with `heatmap_utils.generate_rice_faiding_channel` and tune the
ratio to move the channel from "pure LoS" (ratio → ∞) to "rich scattering"
(ratio → 0). With low ratio the inter-RIS channel C becomes essentially
full-rank, which is the regime the original stochastic_K4_N36 runs use.

Outputs: PDFs in `chain_analysis_scripts/figures/rice_ratio/`.

Usage:
    python chain_analysis_scripts/rice_ratio_sweep.py
    python chain_analysis_scripts/rice_ratio_sweep.py --ratios 0.01 0.1 0.6 5 50
"""

import argparse, copy, os, sys
from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parent))

from _common import (
    configure_heatmap_runtime,
    compute_receiver_metrics,
    chain_diag_magnitudes,
    build_stochastic_channel_matrix,
)
from heatmap_situations import situations


DEFAULT_RATIOS = [1e-3, 1e-2, 0.1, 0.6, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--N', type=int, default=36)
    p.add_argument('--Pt_dbm', type=float, default=60.0)
    p.add_argument('--num_symbols', type=int, default=500)
    p.add_argument('--ratios', type=float, nargs='+', default=DEFAULT_RATIOS,
                   help='Rice K-factor values to sweep')
    p.add_argument('--total_power', type=float, default=1.0,
                   help='total_power param of generate_rice_faiding_channel')
    p.add_argument('--trials', type=int, default=3,
                   help='# independent channel realizations averaged per ratio')
    p.add_argument('--diag_trials', type=int, default=6,
                   help='# random P realizations for |diag(G·chain)|')
    p.add_argument('--out_dir', default=str(THIS_DIR / 'figures' / 'rice_ratio'))
    p.add_argument('--no_compare_orientations', action='store_true',
                   help='Skip the orientation-on-vs-off overlay (runs each scenario '
                        'once instead of twice)')
    p.add_argument('--beamforming', choices=['random', 'max_gain_fair'],
                   default='random',
                   help='Null-space coefficient choice. "random" (default) draws '
                        'Gaussian a per symbol. "max_gain_fair" picks the deterministic '
                        'a maximizing min per-receiver gain (Erika thesis sec. 3.2.1). '
                        'Run twice with both values to compare regimes.')
    return p.parse_args()


ORIENT_MODES = (
    ('orient_on',  '-',  'o',   'orient ON  (as defined)'),
    ('orient_off', '--', 's',   'orient OFF (no cos atten)'),
)

def situation_for_mode(situation, mode):
    sit = copy.deepcopy(situation)
    if mode == 'orient_off':
        sit.pop('ris_orientations', None)
    return sit


def _accum(into: Dict[str, list], key, val):
    into.setdefault(key, []).append(val)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_heatmap_runtime(K=args.K, N=args.N, num_symbols=args.num_symbols,
                              Pt_dbm=args.Pt_dbm, beamforming=args.beamforming)

    targets = [s for s in situations if s.get('calculate', False)]
    print(f'Sweeping Rice ratio for: {[s["simulation_name"] for s in targets]}')
    print(f'Ratios: {args.ratios}')

    # records[scenario][mode][receiver][metric] = list over ratios (means over trials)
    records: Dict[str, Dict[str, Dict[str, Dict[str, list]]]] = {}
    scatter_rows = []  # for the correlation scatter (orient_on only)

    active_modes = [ORIENT_MODES[0]] if args.no_compare_orientations else list(ORIENT_MODES)

    for situation in targets:
        sname = situation['simulation_name']
        records[sname] = {}
        for mode_key, _ls, _mk, _lbl in active_modes:
            records[sname][mode_key] = {}
            base_sit = situation_for_mode(situation, mode_key)
            for ratio in args.ratios:
                # average over a few independent random channel realizations
                per_trial: Dict[str, Dict[str, list]] = {}
                for trial in range(args.trials):
                    cm = build_stochastic_channel_matrix(
                        base_sit, args.K, args.N, ratio=ratio,
                        total_power=args.total_power, seed=10_000 + trial)
                    try:
                        metrics, ber_hm, chains = compute_receiver_metrics(base_sit, cm)
                    except Exception as e:
                        print(f'  [{sname} / {mode_key}] ratio={ratio}: failed: {e}')
                        continue

                    for r_lbl, m in metrics.items():
                        if 'error' in m:
                            continue
                        per_trial.setdefault(r_lbl, {})
                        pt = per_trial[r_lbl]
                        for k in ('snr_active', 'snr_product', 'ber_active', 'ber_product'):
                            _accum(pt, k, m[k])

                        links = chains.get(r_lbl, []) or []
                        H_link = next((l for l in links if l['kind'] == 'H'), None)
                        C_links = [l for l in links if l['kind'] == 'C']
                        G_link = next((l for l in links if l['kind'] == 'G'), None)
                        def get(link, key, default=np.nan):
                            return link['props'][key] if link and link['props'] else default

                        _accum(pt, 'rank_H', get(H_link, 'eff_rank'))
                        _accum(pt, 'cond_H', get(H_link, 'cond'))
                        _accum(pt, 'fro_H',  get(H_link, 'frob_sq'))
                        _accum(pt, 'rank_G', get(G_link, 'eff_rank'))
                        _accum(pt, 'cond_G', get(G_link, 'cond'))
                        _accum(pt, 'fro_G',  get(G_link, 'frob_sq'))
                        if C_links:
                            _accum(pt, 'min_rank_C', min(c['props']['eff_rank'] for c in C_links))
                            _accum(pt, 'max_cond_C', max(c['props']['cond']     for c in C_links))
                            _accum(pt, 'min_fro_C',  min(c['props']['frob_sq'] for c in C_links))
                        else:
                            _accum(pt, 'min_rank_C', np.nan)
                            _accum(pt, 'max_cond_C', np.nan)
                            _accum(pt, 'min_fro_C',  np.nan)

                        try:
                            diags = chain_diag_magnitudes(ber_hm, cm, r_lbl,
                                                          n_trials=args.diag_trials)
                            _accum(pt, 'mean_diag_mag',
                                   float(np.mean(diags)) if diags is not None else np.nan)
                        except Exception:
                            _accum(pt, 'mean_diag_mag', np.nan)

                # average trials, store
                for r_lbl, vals in per_trial.items():
                    bucket = records[sname][mode_key].setdefault(r_lbl, {})
                    bucket.setdefault('ratio', []).append(ratio)
                    for k, lst in vals.items():
                        arr = np.array(lst, dtype=float)
                        finite = arr[np.isfinite(arr)]
                        mean = float(np.mean(finite)) if finite.size else np.nan
                        bucket.setdefault(k, []).append(mean)
                    if mode_key == 'orient_on':
                        scatter_rows.append({
                            'scenario': sname, 'receiver': r_lbl, 'ratio': ratio,
                            'snr_active': bucket['snr_active'][-1],
                            'ber_active': bucket['ber_active'][-1],
                            'min_rank_C': bucket['min_rank_C'][-1],
                            'max_cond_C': bucket['max_cond_C'][-1],
                            'rank_H': bucket['rank_H'][-1],
                            'cond_H': bucket['cond_H'][-1],
                            'mean_diag': bucket['mean_diag_mag'][-1],
                        })
                print(f'  [{sname} / {mode_key}] ratio={ratio}: done ({len(per_trial)} receivers)')

    # ── per-scenario panels ──
    # HeatmapGenerator.__init__ flips text.usetex on and bumps font.size to 22;
    # reset rcParams so our labels render at normal size with no LaTeX.
    plt.rcdefaults()
    plt.rcParams['text.usetex'] = False
    cfg_tag = (f'K={args.K}, N={args.N}, Pt={args.Pt_dbm:.0f} dBm, '
               f'num_symbols={args.num_symbols}, trials={args.trials}, '
               f'total_power={args.total_power}, beamforming={args.beamforming}')
    bf_suffix = '' if args.beamforming == 'random' else f'__{args.beamforming}'

    for sname, by_mode in records.items():
        if not by_mode or not any(by_mode.values()):
            continue
        fig, axes = plt.subplots(3, 2, figsize=(13, 13))
        fig.suptitle(f'Rice ratio sweep — {sname}\n{cfg_tag}\n'
                     f'(active path shown; orient OFF = solid, orient ON = dashed)',
                     fontsize=10)
        ax_snr, ax_ber, ax_rkH, ax_rkC, ax_cdC, ax_diag = axes.flatten()
        colors = plt.cm.tab10.colors

        for mode_key, ls, mk, mode_label in active_modes:
            by_r = by_mode.get(mode_key, {})
            for i, (r_lbl, rec) in enumerate(sorted(by_r.items())):
                c = colors[i % len(colors)]
                ax_snr.plot(rec['ratio'], rec['snr_active'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} {mode_label}')
                ax_ber.plot(rec['ratio'], rec['ber_active'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} {mode_label}')
                ax_rkH.plot(rec['ratio'], rec['rank_H'], marker=mk, linestyle=ls,
                            color=c, label=f'{r_lbl} rank(H) {mode_label}')
                ax_rkH.plot(rec['ratio'], rec['rank_G'], marker=mk, linestyle=ls,
                            color=c, alpha=0.5, label=f'{r_lbl} rank(G) {mode_label}')
                if not all(np.isnan(rec['min_rank_C'])):
                    ax_rkC.plot(rec['ratio'], rec['min_rank_C'], marker=mk, linestyle=ls,
                                color=c, label=f'{r_lbl} min rank(C) {mode_label}')
                    ax_cdC.plot(rec['ratio'], rec['max_cond_C'], marker=mk, linestyle=ls,
                                color=c, label=f'{r_lbl} max cond(C) {mode_label}')
                ax_diag.plot(rec['ratio'], rec['mean_diag_mag'], marker=mk, linestyle=ls,
                             color=c, label=f'{r_lbl} |diag| {mode_label}')

        for ax in (ax_snr, ax_ber, ax_rkH, ax_rkC, ax_cdC, ax_diag):
            ax.set_xscale('log')
            ax.set_xlabel('Rice K-factor (`ratio`)')
            ax.grid(alpha=0.3, which='both')

        ax_snr.set_title('SNR at receivers'); ax_snr.set_ylabel('SNR [dB]')
        ax_snr.legend(fontsize=7)
        ax_ber.set_title('BER at receivers'); ax_ber.set_ylabel('BER')
        ax_ber.set_ylim(0, 0.55); ax_ber.legend(fontsize=7)
        ax_rkH.set_title('rank(H), rank(G)'); ax_rkH.set_ylabel('effective rank')
        ax_rkH.legend(fontsize=7)
        ax_rkC.set_title('min rank(C) along chain'); ax_rkC.set_ylabel('min rank(C)')
        if ax_rkC.get_legend_handles_labels()[0]:
            ax_rkC.legend(fontsize=7)
        else:
            ax_rkC.text(0.5, 0.5, '(single-RIS scenario:\nno inter-RIS link)',
                        transform=ax_rkC.transAxes, ha='center', va='center', alpha=0.6)
        ax_cdC.set_title('max cond(C) along chain'); ax_cdC.set_ylabel('max cond(C)')
        ax_cdC.set_yscale('log')
        if ax_cdC.get_legend_handles_labels()[0]:
            ax_cdC.legend(fontsize=7)
        else:
            ax_cdC.text(0.5, 0.5, '(single-RIS scenario:\nno inter-RIS link)',
                        transform=ax_cdC.transAxes, ha='center', va='center', alpha=0.6)
        ax_diag.set_title('mean |diag(G·chain)|')
        ax_diag.set_ylabel('|α|'); ax_diag.set_yscale('log'); ax_diag.legend(fontsize=7)

        plt.tight_layout()
        stem = sname.replace(" ", "_") + bf_suffix
        for ext in ('pdf', 'png'):
            outfile = out_dir / f'{stem}.{ext}'
            plt.savefig(outfile, format=ext, bbox_inches='tight', dpi=140)
            print(f'Saved {outfile}')
        plt.close(fig)

    # ── correlations across (scenario, receiver, ratio) ──
    if scatter_rows:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'Rice ratio sweep — correlations\n{cfg_tag}', fontsize=11)
        scen_names = sorted({r['scenario'] for r in scatter_rows})
        scen_color = {s: plt.cm.tab10.colors[i % 10] for i, s in enumerate(scen_names)}

        ax = axes[0, 0]
        for r in scatter_rows:
            if np.isfinite(r['min_rank_C']):
                ax.scatter(r['min_rank_C'], r['snr_active'], color=scen_color[r['scenario']])
        ax.set_xlabel('min rank(C)'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs worst inter-RIS rank'); ax.grid(alpha=0.3)

        ax = axes[0, 1]
        for r in scatter_rows:
            if np.isfinite(r['max_cond_C']) and r['max_cond_C'] > 0:
                ax.scatter(r['max_cond_C'], r['snr_active'], color=scen_color[r['scenario']])
        ax.set_xlabel('max cond(C)'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs worst inter-RIS conditioning')
        ax.set_xscale('log'); ax.grid(alpha=0.3, which='both')

        ax = axes[1, 0]
        for r in scatter_rows:
            ax.scatter(r['rank_H'], r['snr_active'], color=scen_color[r['scenario']])
        ax.set_xlabel('rank(H)'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs rank(H)'); ax.grid(alpha=0.3)

        ax = axes[1, 1]
        for r in scatter_rows:
            if np.isfinite(r['mean_diag']) and r['mean_diag'] > 0:
                ax.scatter(r['mean_diag'], r['snr_active'], color=scen_color[r['scenario']])
        ax.set_xlabel('mean |diag(G·chain)|'); ax.set_ylabel('SNR_active [dB]')
        ax.set_title('SNR_active vs post-diag mean diagonal magnitude')
        ax.set_xscale('log'); ax.grid(alpha=0.3, which='both')

        handles = [plt.Line2D([0], [0], marker='o', linestyle='',
                              color=scen_color[s], label=s) for s in scen_names]
        fig.legend(handles=handles, loc='lower center',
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

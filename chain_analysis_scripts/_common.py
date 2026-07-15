"""Shared helpers for the chain-analysis scripts.

Idea: reproduce the same `process_point` math heatmap.py uses on the
legitimate receivers only, plus probe the matrices in the chain
(H_TP_root, every C_PiPj inter-RIS, every G_Pleaf→Rx) for rank /
conditioning / Frobenius norm. That way we can correlate diagonalization
power loss with channel structure without simulating the entire grid.
"""

import sys, os, glob, tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import heatmap as hm
from heatmap import HeatmapGenerator, process_point, calculate_distance
from heatmap_situations import ChannelMatrix
from heatmap_utils import (
    calculate_free_space_path_loss,
    calculate_unit_spatial_signature,
    generate_rice_faiding_channel,
    line_intersects_building,
)
from diagonalization import (
    calculate_ris_reflection_matrice, unify_ris_reflection_matrices,
)


# ──────────────────────────────────────────────────────────────────────
# heatmap.py runtime setup
# ──────────────────────────────────────────────────────────────────────
def configure_heatmap_runtime(K=4, N=36, num_symbols=500, Pt_dbm=60.0,
                              eta=0.9, use_noise_floor=True,
                              snr_db=10, output_dir=None,
                              beamforming='random',
                              disable_angle_attenuation=False):
    """Set the hm.globals/results_folder_* that HeatmapGenerator.__init__
    and process_point read. Returns the chosen output dir."""
    hm.globals['K'] = K
    hm.globals['N'] = N
    hm.globals['num_symbols'] = num_symbols
    hm.globals['use_noise_floor'] = use_noise_floor
    hm.globals['Pt_dbm'] = Pt_dbm
    hm.globals['eta'] = eta
    hm.globals['snr_db'] = snr_db
    hm.globals['beamforming'] = beamforming
    hm.globals['disable_angle_attenuation'] = disable_angle_attenuation
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix='chain_analysis_run_')
    hm.results_folder = output_dir
    hm.results_folder_pdf = os.path.join(output_dir, 'pdf')
    hm.results_folder_data = os.path.join(output_dir, 'data')
    os.makedirs(hm.results_folder_pdf, exist_ok=True)
    os.makedirs(hm.results_folder_data, exist_ok=True)
    return output_dir


# ──────────────────────────────────────────────────────────────────────
# matrix probing
# ──────────────────────────────────────────────────────────────────────
def matrix_props(M: Optional[np.ndarray]) -> Optional[dict]:
    """SVD-based summary used uniformly for H/C/G across both scripts."""
    if M is None or M.size == 0:
        return None
    s = np.linalg.svd(M, compute_uv=False)
    s_max = float(s[0]); s_min = float(s[-1])
    eff_rank = int(np.sum(s > s_max * 1e-2)) if s_max > 0 else 0
    cond = s_max / s_min if s_min > 1e-15 else float('inf')
    return {
        'shape': tuple(M.shape),
        'eff_rank': eff_rank,
        'full_rank': min(M.shape),
        'cond': cond,
        'svds': s,
        'frob_sq': float(np.sum(s ** 2)),
    }


def chain_link_props(ber_hm: HeatmapGenerator,
                     channel_matrix: ChannelMatrix) -> Dict[str, List[dict]]:
    """For each receiver, walk the chain T → … → P_leaf → R and return one
    matrix_props record per link, T-side first."""
    out: Dict[str, List[dict]] = {}
    for lbl, pt in ber_hm.points.items():
        if not lbl.startswith('R'):
            continue
        leaves = [p for p in ber_hm.points
                  if p.startswith('P')
                  and ber_hm.distance_graph[p].get(lbl, np.inf) != np.inf]
        if not leaves:
            out[lbl] = []
            continue
        leaf = leaves[0]
        # walk parent chain leaf → … → T  (collect inter-RIS legs and H)
        inter_links: List[dict] = []
        curr = leaf
        while curr != 'T':
            parent = ber_hm.parent_tree[curr]
            chan = channel_matrix.get(ber_hm.points[parent], ber_hm.points[curr])
            inter_links.append({
                'src': parent, 'dst': curr,
                'kind': 'H' if parent == 'T' else 'C',
                'props': matrix_props(chan),
            })
            curr = parent
        # final leaf → receiver leg
        leaf_link = {
            'src': leaf, 'dst': lbl, 'kind': 'G',
            'props': matrix_props(channel_matrix.get(ber_hm.points[leaf], pt)),
        }
        # T-side first
        out[lbl] = list(reversed(inter_links)) + [leaf_link]
    return out


def chain_diag_magnitudes(ber_hm: HeatmapGenerator,
                          channel_matrix: ChannelMatrix,
                          receiver_label: str,
                          n_trials: int = 8) -> Optional[np.ndarray]:
    """Average |diag(G · chain_to_last_P)| over a few P realizations.

    This is the actual signal magnitude the legitimate receiver sees after
    diagonalization, before any path-loss normalization. The single number
    most directly tied to chain diagonalization quality."""
    leaves = [p for p in ber_hm.points
              if p.startswith('P')
              and ber_hm.distance_graph[p].get(receiver_label, np.inf) != np.inf]
    if not leaves:
        return None
    leaf = leaves[0]
    leaf_pt = ber_hm.points[leaf]
    r_pt = ber_hm.points[receiver_label]
    G = channel_matrix.get(leaf_pt, r_pt)
    if G is None:
        return None
    K, N = G.shape
    eta = hm.globals['eta']

    diags = []
    for trial in range(n_trials):
        np.random.seed(1000 + trial)
        # rebuild Ps along the chain following the same logic as
        # get_new_RIS_configurations, but only for `leaf`
        Ps = {}
        def calc_P(p_label):
            if p_label in Ps:
                return
            connected_Gs = [channel_matrix.get(ber_hm.points[p_label], ber_hm.points[r])
                            for r in ber_hm.points
                            if r.startswith('R')
                            and ber_hm.distance_graph[p_label].get(r, np.inf) != np.inf]
            connected_Gs = [g for g in connected_Gs if g is not None]
            if ber_hm.parent_tree[p_label] == 'T':
                H = channel_matrix.get(ber_hm.points['T'], ber_hm.points[p_label])
                P, _ = calculate_ris_reflection_matrice(
                    K, N, len(connected_Gs), connected_Gs, H, eta)
                Ps[p_label] = (P, H, None)
                return
            P_chain, C_chain = [], []
            prev = p_label
            curr = ber_hm.parent_tree[p_label]
            while curr != 'T':
                if not curr.startswith('P'):
                    curr = ber_hm.parent_tree[curr]; continue
                calc_P(curr)
                P_chain.insert(0, Ps[curr][0])
                C_chain.insert(0, channel_matrix.get(ber_hm.points[prev], ber_hm.points[curr]))
                prev = curr
                curr = ber_hm.parent_tree[curr]
            H = channel_matrix.get(ber_hm.points['T'], ber_hm.points[prev])
            P_prev = unify_ris_reflection_matrices(P_chain, C_chain)
            modified = [g @ P_prev @ C_chain[-1] for g in connected_Gs]
            P, _ = calculate_ris_reflection_matrice(
                K, N, len(connected_Gs), modified, H, eta)
            Ps[p_label] = (P, H, (P_prev, C_chain[-1]))

        try:
            calc_P(leaf)
        except Exception:
            return None
        P_leaf, H_root, chain_pre = Ps[leaf]
        if chain_pre is None:
            chain_to_last = P_leaf @ H_root
        else:
            P_prev, C_last = chain_pre
            chain_to_last = P_prev @ C_last @ P_leaf @ H_root
        eff = G @ chain_to_last
        diags.append(np.abs(np.diag(eff)))
    return np.mean(np.stack(diags, axis=0), axis=0)


# ──────────────────────────────────────────────────────────────────────
# end-to-end per-receiver metrics (reuses process_point exactly)
# ──────────────────────────────────────────────────────────────────────
def compute_receiver_metrics(situation, channel_matrix
                             ) -> Tuple[Dict[str, dict], HeatmapGenerator, Dict[str, List[dict]]]:
    """Run process_point at every receiver pixel. Returns
    (per-receiver dict, the HeatmapGenerator, chain-link summary)."""
    ber_hm = HeatmapGenerator(situation, channel_matrix)
    results: Dict[str, dict] = {}
    for lbl, pt in ber_hm.points.items():
        if not lbl.startswith('R'):
            continue
        gp = ber_hm._point_meters_to_grid(pt)
        grid_pt = {'x': int(gp['x']), 'y': int(gp['y'])}
        try:
            out = process_point(ber_hm, grid_pt)
        except Exception as e:
            results[lbl] = {'pt': pt, 'error': repr(e)}
            continue
        if out is None:
            results[lbl] = {'pt': pt, 'error': 'process_point returned None'}
            continue
        ber, snr, _ = out
        results[lbl] = {
            'pt': pt,
            'snr_product': float(snr['product']),
            'snr_active':  float(snr['active']),
            'snr_T':       float(snr['T']),
            'ber_product': float(ber['product']),
            'ber_active':  float(ber['active']),
        }
    chain = chain_link_props(ber_hm, channel_matrix)
    return results, ber_hm, chain


# ──────────────────────────────────────────────────────────────────────
# Sionna loaders
# ──────────────────────────────────────────────────────────────────────
def find_available_depths(K=4, N=36, los=True) -> List[int]:
    pat = f'heatmap/channel_matrices_K{K}_N{N}_depth*_los{los}'
    depths = []
    for d in glob.glob(pat):
        if not any(f.endswith('.npz') for f in os.listdir(d)):
            continue
        for tok in os.path.basename(d).split('_'):
            if tok.startswith('depth'):
                try:
                    depths.append(int(tok[5:]))
                except ValueError:
                    pass
    return sorted(set(depths))


def load_sionna_channel_matrix(situation, K=4, N=36, depth=3, los=True):
    name = situation['simulation_name']
    p = (f'heatmap/channel_matrices_K{K}_N{N}_depth{depth}_los{los}/'
         f'sionna_channels_{name}_K{K}_N{N}_depth{depth}_los{los}.npz')
    if not os.path.exists(p):
        return None
    return np.load(p, allow_pickle=True)['channel_matrix'].item()


# ──────────────────────────────────────────────────────────────────────
# Stochastic Rice channel builder
# ──────────────────────────────────────────────────────────────────────
def mimo_with_rice(d: float, L: int, K: int,
                   ratio: float = 0.6, total_power: float = 1.0,
                   lam: float = 0.08, k: float = 2) -> np.ndarray:
    """Parameterized version of heatmap_utils.calculate_mimo_channel_gain.
    `ratio` is the Rice K-factor (LoS-to-scatter power ratio); default 0.6
    matches the hardcoded value in calculate_mimo_channel_gain."""
    if d == np.inf:
        return np.zeros((K, L), dtype=complex)
    if d == 0:
        d = 0.5
    delta = lam / 2
    a = calculate_free_space_path_loss(d, lam, k)
    c = np.sqrt(L * K) * np.exp(-1j * 2 * np.pi * d / lam) * a
    e_r = calculate_unit_spatial_signature(0, K, delta)
    e_t = calculate_unit_spatial_signature(0, L, delta)
    H = c * (e_r @ e_t.T.conj())
    H = H * generate_rice_faiding_channel(L, K, ratio, total_power)
    return H


def build_stochastic_channel_matrix(situation, K: int, N: int,
                                    ratio: float = 0.6, total_power: float = 1.0,
                                    seed: Optional[int] = None) -> ChannelMatrix:
    """Build a ChannelMatrix containing only the special-point channels (T,
    RIS, R). HeatmapGenerator/process_point never need the grid channels for
    receiver-only evaluation, so we save the time."""
    if seed is not None:
        np.random.seed(seed)
    cm = ChannelMatrix()
    cm.situation_name = situation['simulation_name']
    cm.metadata = {
        'K': K, 'N': N,
        'width': situation['width'], 'height': situation['height'],
        'resolution': situation['resolution'],
    }
    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']
    buildings = situation['buildings']

    labeled = [('T', transmitter, K)]
    for i, p in enumerate(ris_points):
        labeled.append((f'P{i+1}', p, N))
    for i, r in enumerate(receivers):
        labeled.append((f'R{i+1}', r, K))

    for src_label, src_pt, dim_src in labeled:
        if src_label[0] == 'R':
            continue
        for dst_label, dst_pt, dim_dst in labeled:
            if src_label == dst_label:
                continue
            if line_intersects_building(buildings, src_pt, dst_pt):
                continue
            d = calculate_distance(src_pt, dst_pt)
            H = mimo_with_rice(d, dim_src, dim_dst, ratio, total_power)
            cm.set(src_pt, dst_pt, H)
    return cm

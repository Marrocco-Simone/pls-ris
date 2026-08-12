"""Fine-resolution BER zoom around R1 for the paper scenarios.

Paolo's request: render a square of side 2-3 lambda centered on the receiver,
without the receiver point and label, to see at what fraction of lambda the
low-BER microarea falls.

The script is self-contained and runs locally:
1. Computes the labeled-link Sionna channels (T->P, P->P, P->R) with the same
   actor conventions, solver parameters, and seed as compute_sionna_channels.py.
   If the standard channel npz for the config exists under
   heatmap/channel_matrices_*, it is loaded instead.
2. Ray-traces the channels from each visible source to a fine grid of points
   (default step lambda/16) inside a square of half-side --half_lam around R1,
   with the same 1xK grid-actor convention the production heatmaps use.
   Fine channels are cached to an npz and reused on rerun.
3. Precomputes the per-symbol RIS configurations through heatmap.py's own
   HeatmapGenerator, evaluates the BER at every fine point with the same
   symbol loop as heatmap.process_point, and renders one PDF per path-loss
   model with axes in lambda units.

Usage:
    source .venv/bin/activate
    python zoom_ber_r1.py                          # all three paper scenarios
    python zoom_ber_r1.py --scenario "Single Reflection v2" --num_symbols 1000
Outputs go to heatmap/zoom_r1/.
"""
import argparse
import gc
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from multiprocess import Pool, cpu_count  # pyright: ignore[reportAttributeAccessIssue]

import compute_sionna_channels as csc
import heatmap as hm
from heatmap_situations import situations, Situation, Point, ChannelMatrix
from heatmap_utils import line_intersects_building, is_point_inside_building
from noise_power_utils import calculate_signal_power, create_random_noise_vector_from_noise_floor
from heatmap_utils import calculate_signal_power_from_channel_using_ssk
from ber import simulate_ssk_transmission_direct, simulate_ssk_transmission_reflection
from sionna_utils import Actor, create_tx_actor, create_ris_actor, calculate_orientation, resolve_ris_yaw
from sionna.rt import load_scene, Camera, PathSolver, mi  # pyright: ignore[reportMissingImports]
import drjit as dr  # pyright: ignore[reportMissingImports]

LAMBDA = csc.SPEED_OF_LIGHT / csc.SCENE_FREQUENCY_HZ  # ~0.0857 m at 3.5 GHz
PAPER_SCENARIOS = [
    'Single Reflection v2',
    'RISs in series, only final v2',
    'RISs in parallel v2',
]
OUT_DIR = 'heatmap/zoom_r1'
CHECKPOINT_EVERY = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Fine BER zoom around R1')
    parser.add_argument('--scenario', action='append', default=None,
                        help='Scenario name (repeatable; default: the three paper v2 scenarios)')
    parser.add_argument('--K', type=int, default=4)
    parser.add_argument('--N', type=int, default=144)
    parser.add_argument('--max_depth', type=int, default=5)
    parser.add_argument('--num_symbols', type=int, default=1000)
    parser.add_argument('--Pt_dbm', type=float, default=30.0)
    parser.add_argument('--eta', type=float, default=0.9)
    parser.add_argument('--half_lam', type=float, default=1.5,
                        help='Half-side of the zoom square in lambda units (default 1.5 -> side 3 lambda)')
    parser.add_argument('--step_lam', type=float, default=1 / 16,
                        help='Grid step in lambda units (default 1/16)')
    return parser.parse_args()


def find_situation(name: str) -> Situation:
    for situation in situations:
        if situation['simulation_name'] == name:
            return situation
    raise ValueError(f'Unknown scenario: {name}')


def labeled_points(situation: Situation) -> Dict[str, Point]:
    points: Dict[str, Point] = {'T': situation['transmitter']}
    for i, p in enumerate(situation['ris_points']):
        points[f'P{i + 1}'] = p
    for i, r in enumerate(situation['receivers']):
        points[f'R{i + 1}'] = r
    return points


def build_source_actors(situation: Situation) -> Tuple[List[Actor], List[Point]]:
    K, N = csc.sionna_globals['K'], csc.sionna_globals['N']
    transmitter = situation['transmitter']
    receivers = situation['receivers']
    actor_T = create_tx_actor(transmitter, situation['ris_points'], receivers, K, situation['buildings'])
    actors_P = []
    for i, ris_point in enumerate(situation['ris_points']):
        yaw = resolve_ris_yaw(situation, i, ris_point, transmitter, receivers)
        actors_P.append(create_ris_actor(f'P{i + 1}', ris_point, yaw, N))
    return [actor_T] + actors_P, [transmitter] + situation['ris_points']


def open_scene(situation: Situation):
    scene_path = f"mesh_scene/{situation['simulation_name']}.xml"
    if not os.path.exists(scene_path):
        raise FileNotFoundError(f'Scene file not found: {scene_path}')
    scene = load_scene(scene_path)
    scene.frequency = csc.SCENE_FREQUENCY_HZ
    cam = Camera(position=mi.Point3f([situation['width'] / 2, situation['height'] / 2, 30]),
                 look_at=[situation['width'] / 2, situation['height'] / 2, 0])
    return scene, cam, PathSolver()


def compute_dest_channels(scene, cam, p_solver, situation: Situation,
                          dest_point: Point, dest_name: str, dim_dest: int,
                          channel_matrix: ChannelMatrix,
                          source_actors: List[Actor], source_points: List[Point]) -> None:
    """Compute the channel from every visible source to one destination point,
    with the same grid-actor convention as compute_sionna_channels.py."""
    transmitter = situation['transmitter']
    grid_actor = Actor(dest_name,
                       (dest_point['x'], dest_point['y'], 1.5),
                       calculate_orientation(dest_point, transmitter),
                       rows=1, cols=dim_dest)
    for source_actor, source_point in zip(source_actors, source_points):
        if source_point['x'] == dest_point['x'] and source_point['y'] == dest_point['y']:
            continue
        if channel_matrix.has_channel(source_point, dest_point):
            continue
        if line_intersects_building(situation['buildings'], source_point, dest_point):
            continue
        channel = csc.compute_channel_matrix(scene, cam, source_actor, grid_actor, p_solver)
        channel_matrix.set(source_point, dest_point, channel)


def load_or_compute_fixed_channels(situation: Situation) -> ChannelMatrix:
    """Labeled-link channels (T->P, P->P, P->R): load the production npz when
    present, otherwise ray-trace only those links (a handful of solves)."""
    sg = csc.sionna_globals
    name = situation['simulation_name']
    std_dir = f"heatmap/channel_matrices_K{sg['K']}_N{sg['N']}_depth{sg['max_depth']}_los{sg['los']}"
    std_file = os.path.join(std_dir, f"sionna_channels_{name}_K{sg['K']}_N{sg['N']}"
                                     f"_depth{sg['max_depth']}_los{sg['los']}.npz")
    cache_file = os.path.join(OUT_DIR, f"fixed_channels_{name}_K{sg['K']}_N{sg['N']}"
                                       f"_depth{sg['max_depth']}.npz")
    for candidate in (std_file, cache_file):
        if not os.path.exists(candidate):
            continue
        print(f'Loading fixed channels: {candidate}')
        data = np.load(candidate, allow_pickle=True)
        channel_matrix = data['channel_matrix'][0]
        try:
            hm._fill_missing_special_channels(channel_matrix, situation)
            return channel_matrix
        except ValueError as e:
            print(f'Cache incomplete, recomputing: {e}')

    print(f'Computing fixed labeled-link channels for "{name}"...')
    channel_matrix = ChannelMatrix()
    channel_matrix.situation_name = name
    channel_matrix.metadata = {'K': sg['K'], 'N': sg['N'], 'max_depth': sg['max_depth'],
                               'los': sg['los'], 'resolution': situation['resolution']}
    scene, cam, p_solver = open_scene(situation)
    source_actors, source_points = build_source_actors(situation)
    dests = ([(situation['transmitter'], 'T', sg['K'])] +
             [(p, f'P{i + 1}', sg['N']) for i, p in enumerate(situation['ris_points'])] +
             [(r, f'R{i + 1}', sg['K']) for i, r in enumerate(situation['receivers'])])
    for dest_point, dest_name, dim_dest in tqdm(dests, desc='Fixed links'):
        compute_dest_channels(scene, cam, p_solver, situation, dest_point,
                              f'Fixed_{dest_name}', dim_dest, channel_matrix,
                              source_actors, source_points)
    del scene, p_solver
    dr.sync_thread()
    dr.flush_malloc_cache()
    gc.collect()
    np.savez_compressed(cache_file, channel_matrix=np.array([channel_matrix], dtype=object))
    print(f'Saved fixed channels to {cache_file}')
    return channel_matrix


def fine_grid_offsets(half_lam: float, step_lam: float) -> np.ndarray:
    n = int(round(half_lam / step_lam))
    return np.arange(-n, n + 1) * step_lam * LAMBDA


def compute_fine_channels(situation: Situation, receiver: Point, r_label: str,
                          offsets: np.ndarray, step_lam: float) -> ChannelMatrix:
    """Ray-trace source->point channels for every fine point around the given
    receiver. Cached to an npz keyed by step only (points are keyed by their
    coordinates), so enlarging --half_lam reuses all inner points."""
    sg = csc.sionna_globals
    name = situation['simulation_name']
    cache_file = os.path.join(
        OUT_DIR,
        f"zoom_channels_{name}_K{sg['K']}_N{sg['N']}_depth{sg['max_depth']}"
        f"_step{step_lam:g}_{r_label}.npz")

    if os.path.exists(cache_file):
        data = np.load(cache_file, allow_pickle=True)
        fine = data['channel_matrix'][0]
        done = set(tuple(k) for k in data['done_points'])
        print(f'Loaded fine-channel cache: {len(done)} points done')
    else:
        fine = ChannelMatrix()
        done = set()

    points = []
    for dy in offsets:
        for dx in offsets:
            point: Point = {'x': receiver['x'] + dx, 'y': receiver['y'] + dy}
            if (point['x'], point['y']) in done:
                continue
            if is_point_inside_building(point, situation['buildings']):
                done.add((point['x'], point['y']))
                continue
            points.append(point)

    if not points:
        return fine

    def save():
        np.savez_compressed(cache_file,
                            channel_matrix=np.array([fine], dtype=object),
                            done_points=np.array(sorted(done)))

    scene, cam, p_solver = open_scene(situation)
    source_actors, source_points = build_source_actors(situation)
    since_checkpoint = 0
    for idx, point in enumerate(tqdm(points, desc=f'Fine grid around {r_label} ({name})')):
        compute_dest_channels(scene, cam, p_solver, situation, point,
                              f'Zoom_{idx}', sg['K'], fine,
                              source_actors, source_points)
        done.add((point['x'], point['y']))
        since_checkpoint += 1
        if since_checkpoint >= CHECKPOINT_EVERY:
            save()
            since_checkpoint = 0
            dr.flush_malloc_cache()
            gc.collect()
    save()
    del scene, p_solver
    dr.sync_thread()
    dr.flush_malloc_cache()
    gc.collect()
    return fine


def evaluate_point(bh: 'hm.HeatmapGenerator', situation: Situation, point: Point,
                   channel_gain_from: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Same symbol loop as heatmap.process_point, for an arbitrary metric point.
    Returns {'ber': {...}, 'snr': {...}} per path loss model."""
    K = hm.globals['K']
    num_symbols = hm.globals['num_symbols']
    buildings = situation['buildings']

    distance_from: Dict[str, float] = {}
    for label, lp in bh.points.items():
        if line_intersects_building(buildings, point, lp):
            distance_from[label] = np.inf
        else:
            distance_from[label] = hm.calculate_distance(point, lp)

    B = channel_gain_from.get('T', np.zeros((K, K), dtype=complex))
    has_direct_path = distance_from['T'] != np.inf and 'T' in channel_gain_from

    total_attens: Dict[str, float] = {}
    for p_label in bh.points.keys():
        if p_label[0] != 'P':
            continue
        if distance_from.get(p_label, np.inf) == np.inf:
            continue
        if p_label not in channel_gain_from:
            continue
        yaw_p = bh.ris_orientations.get(p_label)
        leaf_atten = (hm.ris_leg_atten(bh.points[p_label], point, yaw_p)
                      if yaw_p is not None else 1.0)
        total_attens[p_label] = bh.chain_attens[p_label] * leaf_atten

    if not total_attens and not has_direct_path:
        return {'ber': {'product': np.nan, 'active': np.nan},
                'snr': {'product': np.nan, 'active': np.nan}}

    errors = {'product': 0, 'active': 0}
    snr_accum = {'product': 0.0, 'active': 0.0}
    snr_count = {'product': 0, 'active': 0}
    for n in range(num_symbols):
        effective_channel = {
            'product': np.zeros((K, K), dtype=complex),
            'active': np.zeros((K, K), dtype=complex),
        }
        for p_label, total_atten in total_attens.items():
            F = channel_gain_from[p_label]
            PH = bh.chain_to_last_P_stack[p_label][n]
            norm_p = bh.norm_factors_stack[p_label][n]
            effective_channel['product'] += total_atten * (F @ PH)
            effective_channel['active'] += total_atten * (F @ (PH * norm_p))
        noise = create_random_noise_vector_from_noise_floor(K)
        for pl in ('product', 'active'):
            if has_direct_path:
                errors[pl] += simulate_ssk_transmission_direct(K, B, effective_channel[pl], noise, hm.globals['Pt_dbm'])
            else:
                errors[pl] += simulate_ssk_transmission_reflection(K, effective_channel[pl], noise, hm.globals['Pt_dbm'])
        noise_power = calculate_signal_power(noise)
        if noise_power > 0:
            for pl in ('product', 'active'):
                total_channel = (B + effective_channel[pl]) if has_direct_path else effective_channel[pl]
                signal_power = calculate_signal_power_from_channel_using_ssk(K, total_channel, hm.globals['Pt_dbm'])
                if signal_power > 0:
                    snr_accum[pl] += 10 * np.log10(signal_power / noise_power)
                    snr_count[pl] += 1
    return {
        'ber': {pl: errors[pl] / num_symbols for pl in ('product', 'active')},
        'snr': {pl: (snr_accum[pl] / snr_count[pl]) if snr_count[pl] > 0 else np.nan
                for pl in ('product', 'active')},
    }


_eval_ctx = None
_EMPTY_RESULT = {'ber': {'product': np.nan, 'active': np.nan},
                 'snr': {'product': np.nan, 'active': np.nan}}


def _eval_init(bh, situation, fine, receiver, offsets):
    global _eval_ctx
    _eval_ctx = (bh, situation, fine, receiver, offsets)
    unique_seed = (int(time.time() * 1000000) % (2 ** 32) + os.getpid() * 1000) % (2 ** 32)
    np.random.seed(unique_seed)


def _eval_cell(cell):
    j, i = cell
    bh, situation, fine, receiver, offsets = _eval_ctx
    point: Point = {'x': receiver['x'] + offsets[i], 'y': receiver['y'] + offsets[j]}
    if is_point_inside_building(point, situation['buildings']):
        return j, i, _EMPTY_RESULT
    channel_gain_from: Dict[str, np.ndarray] = {}
    for label, lp in bh.points.items():
        if label[0] == 'R':
            continue
        channel = fine.get(lp, point)
        if channel is not None:
            channel_gain_from[label] = channel
    if not channel_gain_from:
        return j, i, _EMPTY_RESULT
    return j, i, evaluate_point(bh, situation, point, channel_gain_from)


def _render_map(grid: np.ndarray, half_lam: float, out_path: str,
                cmap_name: str, vmin: float, vmax: float,
                cbar_label: str, cbar_ticks=None) -> None:
    # configure_latex() (run by HeatmapGenerator's scenario render) sets large
    # global font sizes; use explicit sizes here so the ticks stay readable.
    fig, ax = plt.subplots(figsize=(5, 4.2))
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color='gray')
    im = ax.imshow(grid, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=(-half_lam, half_lam, -half_lam, half_lam))
    ax.set_xlabel(r'$x$ offset from receiver ($\lambda$)', fontsize=14)
    ax.set_ylabel(r'$y$ offset from receiver ($\lambda$)', fontsize=14)
    tick_step = 0.5 if half_lam <= 2 else 1.0
    ticks = np.arange(-np.floor(half_lam / tick_step) * tick_step,
                      half_lam + 0.01, tick_step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=12)
    ax.grid(True, color='white', alpha=0.25, linewidth=0.5)
    cbar = fig.colorbar(im, ax=ax, ticks=cbar_ticks)
    cbar.set_label(cbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(out_path, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


def render_zoom(ber: np.ndarray, half_lam: float, out_path: str) -> None:
    _render_map(ber, half_lam, out_path, 'viridis', 0.0, 0.5, 'BER',
                cbar_ticks=np.arange(0.0, 0.51, 0.1))


def render_snr_zoom(snr: np.ndarray, half_lam: float, out_path: str) -> None:
    """SNR map in the dynamic style of the paper (afmhot, 2-98 percentile scale)."""
    vals = snr[np.isfinite(snr)]
    if vals.size == 0:
        print(f'No finite SNR values, skipping {out_path}')
        return
    lo, hi = np.percentile(vals, [2, 98])
    if hi <= lo:
        lo, hi = float(vals.min()), float(vals.max() + 1e-9)
    _render_map(snr, half_lam, out_path, 'afmhot', float(lo), float(hi), 'SNR [dB]')


def render_results(base: str, r_label: str, ber: Dict[str, np.ndarray],
                   snr: Dict[str, np.ndarray], half_lam: float) -> None:
    tag = f"symbols{hm.globals['num_symbols']}"
    for pl in ('product', 'active'):
        render_zoom(ber[pl], half_lam, os.path.join(
            OUT_DIR, f'{base} - BER zoom {r_label} {tag} path loss {pl}.pdf'))
        render_snr_zoom(snr[pl], half_lam, os.path.join(
            OUT_DIR, f'{base} - SNR zoom {r_label} {tag} path loss {pl}.pdf'))


def run_scenario(situation: Situation, half_lam: float, step_lam: float) -> None:
    name = situation['simulation_name']
    print(f"\n{'=' * 60}\nScenario: {name}\n{'=' * 60}")

    base = f"{name} (K = {hm.globals['K']}, N = {hm.globals['N']})"
    offsets = fine_grid_offsets(half_lam, step_lam)
    n_side = len(offsets)
    print(f'Zoom grid: {n_side} x {n_side} points, step {step_lam:g} lambda '
          f'({step_lam * LAMBDA * 1000:.1f} mm), square side {2 * half_lam:g} lambda '
          f'({2 * half_lam * LAMBDA * 100:.1f} cm)')

    fixed = None
    bh = None
    for r_idx, receiver in enumerate(situation['receivers']):
        r_label = f'R{r_idx + 1}'
        result_file = os.path.join(
            OUT_DIR, f"{base} - zoom {r_label} symbols{hm.globals['num_symbols']}.npz")

        if os.path.exists(result_file):
            data = np.load(result_file)
            required = {'ber_product', 'ber_active', 'snr_product', 'snr_active'}
            if required <= set(data.files) and data['ber_product'].shape[0] >= n_side:
                print(f'Result data found for {r_label}; re-rendering the PDFs only.')
                half_saved = float(data['offsets_m'].max() / data['lambda_m'])
                ber = {pl: data[f'ber_{pl}'] for pl in ('product', 'active')}
                snr = {pl: data[f'snr_{pl}'] for pl in ('product', 'active')}
                render_results(base, r_label, ber, snr, half_saved)
                continue

        if fixed is None:
            fixed = load_or_compute_fixed_channels(situation)
        fine = compute_fine_channels(situation, receiver, r_label, offsets, step_lam)

        if bh is None:
            hm.results_folder = OUT_DIR
            hm.results_folder_pdf = OUT_DIR
            hm.results_folder_data = OUT_DIR
            bh = hm.HeatmapGenerator(situation, fixed)
            bh.precompute_ris_configurations(hm.globals['num_symbols'])

        cells = [(j, i) for j in range(n_side) for i in range(n_side)]
        ber = {pl: np.full((n_side, n_side), np.nan) for pl in ('product', 'active')}
        snr = {pl: np.full((n_side, n_side), np.nan) for pl in ('product', 'active')}
        n_processes = min(cpu_count(), hm.max_cpu_count)
        print(f'Evaluating {len(cells)} points around {r_label} with {n_processes} CPU cores.')
        with Pool(processes=n_processes, initializer=_eval_init,
                  initargs=(bh, situation, fine, receiver, offsets)) as pool:
            for j, i, res in tqdm(pool.imap(_eval_cell, cells), total=len(cells),
                                  desc=f'Zoom points ({r_label})'):
                for pl in ('product', 'active'):
                    ber[pl][j, i] = res['ber'][pl]
                    snr[pl][j, i] = res['snr'][pl]

        render_results(base, r_label, ber, snr, half_lam)
        np.savez_compressed(result_file,
                            ber_product=ber['product'], ber_active=ber['active'],
                            snr_product=snr['product'], snr_active=snr['active'],
                            offsets_m=offsets, lambda_m=LAMBDA,
                            num_symbols=hm.globals['num_symbols'])


def main() -> None:
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    hm.globals['K'] = args.K
    hm.globals['N'] = args.N
    hm.globals['num_symbols'] = args.num_symbols
    hm.globals['Pt_dbm'] = args.Pt_dbm
    hm.globals['eta'] = args.eta
    hm.globals['use_noise_floor'] = True

    csc.sionna_globals['K'] = args.K
    csc.sionna_globals['N'] = args.N
    csc.sionna_globals['max_depth'] = args.max_depth

    names = args.scenario or PAPER_SCENARIOS
    for name in names:
        run_scenario(find_situation(name), args.half_lam, args.step_lam)


if __name__ == '__main__':
    main()

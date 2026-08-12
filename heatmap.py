import argparse
import copy
import glob
import os
import re

for thread_env_var in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
):
    os.environ.setdefault(thread_env_var, '1')

import matplotlib.colors
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
# * pip install PyQt6
import PyQt6
from typing import List, Tuple, Literal, Dict, TypedDict, TypeVar
from numpy import ndarray
from tqdm import tqdm
import time
from multiprocess import Pool, cpu_count # pyright: ignore[reportAttributeAccessIssue]
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

from diagonalization import (
  calculate_ris_reflection_matrice,
  unify_ris_reflection_matrices,
  verify_matrix_is_diagonal,
  print_effective_channel,
)
from quantization import quantize_phases, quantize_and_repair
from csi_utils import add_csi_noise
from ber import (
    simulate_ssk_transmission_reflection,
    simulate_ssk_transmission_direct,
)
from noise_power_utils import (
    calculate_channel_power,
    calculate_signal_power,
    create_random_noise_vector_from_noise_floor,
    create_random_noise_vector_from_snr,
)
from heatmap_utils import (
    calculate_signal_power_from_channel_using_ssk,
    calculate_free_space_path_loss,
    calculate_mimo_channel_gain,
    line_intersects_building,
    is_point_inside_building,
    get_normalize_factor
)
from heatmap_situations import (
    Building,
    Point,
    Situation,
    situations,
    ChannelMatrix
)
from sionna_channel_power_heatmap import render_power_heatmap
from sionna_utils import cos_incidence, calculate_orientation, resolve_ris_yaw


def apply_phase_quantization(P: ndarray, Gs: List[ndarray], H: ndarray) -> ndarray:
    """Apply the --phase_bits/--quant_mode hardware constraint to a freshly
    computed reflection matrix. With no receivers there are no
    diagonalization constraints to repair, so the config is only rounded."""
    bits = globals['phase_bits']
    if bits is None:
        return P
    p = np.diag(P)
    if globals['quant_mode'] == 'repair' and len(Gs) > 0:
        p_q = quantize_and_repair(p, bits, globals['K'], Gs, H, globals['eta'])
    else:
        p_q = quantize_phases(p, bits)
    return np.diag(p_q)


def ris_leg_atten(ris_point: Point, other_point: Point, ris_yaw: float) -> float:
    c = max(cos_incidence(ris_point, other_point, ris_yaw), 0.0)
    if c <= 0.0:
        return 0.0
    # return float(np.sqrt(c ** 3))
    return 1.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments to override globals."""
    parser = argparse.ArgumentParser(
        description='RIS Physical Layer Security Heatmap Simulation'
    )
    
    # Add arguments for each global
    parser.add_argument('--K', type=int, help='Number of transmit antennas')
    parser.add_argument('--N', type=int, help='Number of RIS elements')
    parser.add_argument('--num_symbols', type=int, help='Number of symbols to simulate')
    parser.add_argument('--use_noise_floor', dest='use_noise_floor', action='store_true',
                        help='Use noise floor mode')
    parser.add_argument('--no_use_noise_floor', dest='use_noise_floor', action='store_false',
                        help='Use fixed SNR mode (default)')
    parser.set_defaults(use_noise_floor=None)  # None means "not specified"
    parser.add_argument('--Pt_dbm', type=float, help='Transmission power in dBm')
    parser.add_argument('--eta', type=float, help='RIS reflection efficiency')
    parser.add_argument('--snr_db', type=int, help='SNR in dB (for fixed SNR mode)')
    parser.add_argument('--sionna_channels_path', type=str, default=None,
                        help='Path to Sionna channel matrices directory (enables Sionna mode)')
    parser.add_argument('--disable_angle_attenuation', dest='disable_angle_attenuation',
                        action='store_true',
                        help='Force-disable cos³ angle attenuation even when '
                             'ris_orientations is set in the situation. Sanity-check '
                             'toggle; equivalent to removing ris_orientations from '
                             'every situation but without editing the file.')
    parser.set_defaults(disable_angle_attenuation=None)
    parser.add_argument('--beamforming', type=str,
                        choices=['random', 'max_gain', 'max_gain_fair'],
                        default=None,
                        help='How to pick the null-space coefficient vector a. '
                             '"random" (default) draws a Gaussian per symbol (PLS-friendly). '
                             '"max_gain" maximizes the summed per-receiver gain, '
                             '"max_gain_fair" the minimum per-receiver gain '
                             '(Erika Scaltrito\'s thesis sec. 3.2.1); both are deterministic: '
                             'best-case SNR, no PLS guarantee.')
    parser.add_argument('--csi_snr_db', type=float, default=None,
                        help='Simulate imperfect CSI: the controller computes P from '
                             'channel estimates corrupted by Gaussian error at this '
                             'CSI SNR in dB (one estimation realization per run, i.e. '
                             'one coherence block); the grid evaluation always uses '
                             'the true channels. Default: perfect CSI.')
    parser.add_argument('--phase_bits', type=int, default=None,
                        help='Quantize each RIS phase to a 2^bits codebook '
                             '(default: continuous phases).')
    parser.add_argument('--quant_mode', type=str, choices=['round', 'repair'],
                        default=None,
                        help='With --phase_bits: "round" (default) snaps the optimized '
                             'phases to the codebook (introduces off-diagonal leakage); '
                             '"repair" keeps the rounded phases and re-solves the real '
                             'per-element amplitudes inside the null space (exact '
                             'diagonalization, needs amplitude control and '
                             'N > 2*J*K*(K-1); see phase_quantization.py).')
    parser.add_argument('--render_power_pdfs', dest='render_power_pdfs',
                        action='store_true', default=None,
                        help='Also render the regenerable per-source "Power from" and '
                             '"GP from" heatmap PDFs (these are cleaned by '
                             'cleanup_power_pdfs.py). Disabled by default.')

    return parser.parse_args()


def update_globals_from_args(args: argparse.Namespace) -> None:
    """Override globals values with command-line arguments."""
    global globals
    
    if args.K is not None:
        globals['K'] = args.K
    if args.N is not None:
        globals['N'] = args.N
    if args.num_symbols is not None:
        globals['num_symbols'] = args.num_symbols
    if args.use_noise_floor is not None:
        globals['use_noise_floor'] = args.use_noise_floor
    if args.Pt_dbm is not None:
        globals['Pt_dbm'] = args.Pt_dbm
    if args.eta is not None:
        globals['eta'] = args.eta
    if args.snr_db is not None:
        globals['snr_db'] = args.snr_db
    if args.sionna_channels_path is not None:
        globals['sionna_channels_path'] = args.sionna_channels_path
    if args.disable_angle_attenuation is not None:
        globals['disable_angle_attenuation'] = args.disable_angle_attenuation
    if args.beamforming is not None:
        globals['beamforming'] = args.beamforming
    if args.csi_snr_db is not None:
        globals['csi_snr_db'] = args.csi_snr_db
    if args.phase_bits is not None:
        globals['phase_bits'] = args.phase_bits
    if args.quant_mode is not None:
        globals['quant_mode'] = args.quant_mode
    if args.render_power_pdfs is not None:
        globals['render_power_pdfs'] = args.render_power_pdfs


def _extract_sionna_tag(sionna_channels_path: str | None) -> str:
    """Pull depth/los markers out of the sionna channels path so results
    folders for different ray-trace settings don't collide."""
    if not sionna_channels_path:
        return ''
    tag = ''
    m_depth = re.search(r'depth(\d+)', sionna_channels_path)
    if m_depth:
        tag += f'_depth{m_depth.group(1)}'
    m_los = re.search(r'los(True|False)', sionna_channels_path)
    if m_los:
        tag += f'_los{m_los.group(1)}'
    return tag


def compute_results_folders() -> Tuple[str, str, str]:
    """Compute results folder paths based on current globals."""
    prefix = "sionna" if globals['sionna_channels_path'] else "stochastic"
    bf_tag = '' if globals['beamforming'] == 'random' else f'_bf_{globals["beamforming"]}'
    csi_tag = ('' if globals['csi_snr_db'] is None
               else f'_csi{int(globals["csi_snr_db"])}dB')
    quant_tag = ('' if globals['phase_bits'] is None
                 else f'_q{globals["phase_bits"]}{globals["quant_mode"]}')
    sionna_tag = _extract_sionna_tag(globals['sionna_channels_path'])
    results_folder = (
        f'./heatmap/{prefix}_K{globals["K"]}_N{globals["N"]}{sionna_tag}_symbols{globals["num_symbols"]}_eta{int(globals["eta"]*100)}'
        f'_Pt{int(globals["Pt_dbm"])}dBm'
        f'{"_noise_floor" if globals["use_noise_floor"] else f"_fixed_snr{globals["snr_db"]}dB"}'
        f'{bf_tag}{csi_tag}{quant_tag}'
    )
    results_folder_pdf = results_folder + '/pdf'
    results_folder_data = results_folder + '/data'
    return results_folder, results_folder_pdf, results_folder_data

class Globals(TypedDict):
    K: int
    N: int
    num_symbols: int
    use_noise_floor: bool
    Pt_dbm: float
    eta: float
    snr_db: int
    sionna_channels_path: str | None
    disable_angle_attenuation: bool
    beamforming: Literal['random', 'max_gain', 'max_gain_fair']
    csi_snr_db: float | None
    phase_bits: int | None
    quant_mode: Literal['round', 'repair']
    render_power_pdfs: bool

globals: Globals = {
    'K': 4,
    'N': 36,
    'eta': 0.9,
    'num_symbols': 10000,
    'use_noise_floor': True,
    'Pt_dbm': 0.0,
    'snr_db': 10,
    'sionna_channels_path': None,
    'disable_angle_attenuation': False,
    'beamforming': 'random',
    'csi_snr_db': None,
    'phase_bits': None,
    'quant_mode': 'round',
    'render_power_pdfs': False,
}

# Results folders will be computed in main() after CLI argument parsing
results_folder = ''
results_folder_pdf = ''
results_folder_data = ''

max_cpu_count = 100
parallel_processing = True


_worker_ber_heatmap = None


def _worker_init(bh):
    global _worker_ber_heatmap
    _worker_ber_heatmap = bh


def _worker_process_point(point):
    bh = _worker_ber_heatmap
    res = process_point(bh, point)
    if res is None:
        return None
    ber, snr, diag, point_label = res
    return point, ber, snr, diag, point_label


def _worker_precompute_symbol(n):
    bh = _worker_ber_heatmap
    unique_seed = (int(time.time() * 1000000) % (2**32) + os.getpid() * 1000 + n) % (2**32)
    np.random.seed(unique_seed)
    _, chain_to_last_P, norm_factors = bh.get_new_RIS_configurations()
    return chain_to_last_P, norm_factors


_chgen_transmitter = None
_chgen_ris_points = None
_chgen_buildings = None


def _chgen_init(transmitter, ris_points, buildings):
    global _chgen_transmitter, _chgen_ris_points, _chgen_buildings
    _chgen_transmitter = transmitter
    _chgen_ris_points = ris_points
    _chgen_buildings = buildings


def _chgen_compute_grid_channels(point):
    """Compute all channels from source points to a single grid point."""
    transmitter = _chgen_transmitter
    ris_points = _chgen_ris_points
    buildings = _chgen_buildings
    K = globals['K']
    N = globals['N']

    channels: List[Tuple[Point, Point, ndarray]] = []
    is_ris_dest = any(point['x'] == ris['x'] and point['y'] == ris['y'] for ris in ris_points)
    dim_dest = N if is_ris_dest else K

    distance = calculate_distance(transmitter, point)
    if line_intersects_building(buildings, transmitter, point) or distance == np.inf:
        channel = np.zeros((dim_dest, K))
    else:
        channel = calculate_mimo_channel_gain(distance, K, dim_dest)
    channels.append((transmitter, point, channel))

    for source_point in ris_points:
        distance = calculate_distance(source_point, point)
        if line_intersects_building(buildings, source_point, point) or distance == np.inf:
            channel = np.zeros((dim_dest, N))
        else:
            channel = calculate_mimo_channel_gain(distance, N, dim_dest)
        channels.append((source_point, point, channel))
    return channels


def load_or_create_channel_matrix(situation: Situation) -> ChannelMatrix:
    """
    Load pre-computed Sionna channel matrix from file, or create a new random one.

    Args:
        situation: The simulation situation

    Returns:
        ChannelMatrix instance (either loaded from Sionna or with random generation)
    """
    simulation_name = situation['simulation_name']
    
    if globals['sionna_channels_path']:
        sionna_path = globals['sionna_channels_path']
        if not os.path.isdir(sionna_path):
            raise FileNotFoundError(
                f"Sionna channels path does not exist: {sionna_path}. "
                f"Refusing to fall back to stochastic channel generation."
            )

        # Look for Sionna channels in the specified path
        # The filename includes K, N, max_depth, los parameters
        # We search for any file matching the pattern for this situation
        pattern = os.path.join(
            sionna_path,
            f'sionna_channels_{simulation_name}_K{globals["K"]}_N{globals["N"]}*.npz'
        )
        matching_files = glob.glob(pattern)

        if not matching_files:
            raise FileNotFoundError(
                f"No Sionna channel files found matching pattern: {pattern}. "
                f"Refusing to fall back to stochastic channel generation."
            )

        filepath = matching_files[0]  # Use the first match
        print(f"Loading Sionna channel matrix from {filepath}...")
        data = np.load(filepath, allow_pickle=True)
        channel_matrix: ChannelMatrix = data['channel_matrix'].item()

        if not (channel_matrix.metadata['K'] == globals['K'] and
                channel_matrix.metadata['N'] == globals['N'] and
                channel_matrix.metadata['resolution'] == situation['resolution']):
            raise ValueError(
                f"Metadata mismatch for Sionna channels '{simulation_name}' in {filepath}. "
                f"Expected: K={globals['K']}, N={globals['N']}, resolution={situation['resolution']}. "
                f"Found: K={channel_matrix.metadata['K']}, N={channel_matrix.metadata['N']}, "
                f"resolution={channel_matrix.metadata['resolution']}. "
                f"Refusing to fall back to stochastic channel generation."
            )

        print(f"✓ Loaded Sionna channels for '{simulation_name}'")
        _fill_missing_special_channels(channel_matrix, situation)
        return channel_matrix

    print(f"Creating random channel matrix for '{simulation_name}'...")
    channel_matrix = _create_random_channel_matrix(situation)
    print(f"✓ Created random channel matrix")
    return channel_matrix

def _fill_missing_special_channels(channel_matrix: ChannelMatrix, situation: Situation) -> None:
    """Verify all required T→P, T→R, P→P, P→R channels are present in the
    loaded Sionna channel matrix, crashing if any are missing.

    Receivers are never signal sources in this system (DFS in HeatmapGenerator
    stops at R*), so R→* pairs are intentionally skipped.
    """
    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']
    buildings = situation['buildings']

    labeled = [('T', transmitter)]
    for i, p in enumerate(ris_points):
        labeled.append((f'P{i+1}', p))
    for i, r in enumerate(receivers):
        labeled.append((f'R{i+1}', r))

    missing: List[str] = []
    for src_label, src_point in labeled:
        if src_label[0] == 'R':
            continue
        for dst_label, dst_point in labeled:
            if src_label == dst_label:
                continue
            if line_intersects_building(buildings, src_point, dst_point):
                continue
            if channel_matrix.has_channel(src_point, dst_point):
                continue
            missing.append(f'{src_label}→{dst_label}')

    if missing:
        raise ValueError(
            f"Sionna channel matrix is missing required special-point channel(s): "
            f"{', '.join(missing)}. Refusing to fall back to stochastic channel generation."
        )


def _create_random_channel_matrix(situation: Situation) -> ChannelMatrix:
    """Create a ChannelMatrix with randomly generated channels for all connections."""
    channel_matrix = ChannelMatrix()
    channel_matrix.situation_name = situation['simulation_name']
    channel_matrix.metadata = {
        'K': globals['K'],
        'N': globals['N'],
        'width': situation['width'],
        'height': situation['height'],
        'resolution': situation['resolution']
    }

    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    buildings = situation['buildings']
    resolution = situation['resolution']

    # source_points = [transmitter] + ris_points

    grid_width = int(situation['width'] / resolution)
    grid_height = int(situation['height'] / resolution)

    points = []
    # First, add RIS and receiver points as destinations
    for ris_point in ris_points:
        points.append(ris_point)
    for receiver in situation['receivers']:
        points.append(receiver)
    
    # Then add all grid points
    for y in range(grid_height):
        for x in range(grid_width):
            grid_point: Point = {
                'x': x,
                'y': y
            }
            point: Point = {
                'x': grid_point['x'] * resolution,
                'y': grid_point['y'] * resolution
            }
            if not is_point_inside_building(point, buildings):
                # Skip if this point is already a RIS or receiver
                is_special_point = any(
                    point['x'] == p['x'] and point['y'] == p['y'] 
                    for p in ris_points + situation['receivers']
                )
                if not is_special_point:
                    points.append(point)

    n_processes = min(cpu_count(), max_cpu_count)
    print(f"Generating random channels from {len(ris_points)+1} sources to {len(points)} grid points using {n_processes} CPUs...")
    with Pool(processes=n_processes,
              initializer=_chgen_init,
              initargs=(transmitter, ris_points, buildings)) as pool:
        results: List[List[Tuple[Point, Point, ndarray]]] = list(tqdm(
            pool.imap(_chgen_compute_grid_channels, points),
            total=len(points),
            desc="Generating channels"
        ))

    for channel_list in results:
        for source_point, point, channel in channel_list:
            channel_matrix.set(source_point, point, channel)
    return channel_matrix

def _compute_chain_Ps(
    channel_matrix: ChannelMatrix,
    situation: Situation,
    eta: float,
) -> Dict[str, ndarray]:
    """Compute one P per RIS, walking parent chains exactly like
    HeatmapGenerator.get_new_RIS_configurations: a downstream RIS sees its
    receivers through `G_j @ P_prev @ C_last` and is fed by `H = T→root_of_chain`,
    not by a direct T→Pi link. Yaw cos³ attenuation is intentionally omitted
    here — render_power_heatmap re-applies it on the rendered leg.
    """
    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']
    buildings = situation['buildings']

    points: Dict[str, Point] = {'T': transmitter}
    for i, p in enumerate(ris_points):
        points[f'P{i+1}'] = p
    for i, r in enumerate(receivers):
        points[f'R{i+1}'] = r

    def has_los(a: Point, b: Point) -> bool:
        return not line_intersects_building(buildings, a, b)

    parent_tree: Dict[str, str] = {'T': 'T'}
    visited: set = set()
    def assign_parents_dfs(label: str) -> None:
        if label in visited or label.startswith('R'):
            return
        visited.add(label)
        for other_label, other_point in points.items():
            if other_label == label or other_label.startswith('R'):
                continue
            if other_label in parent_tree:
                continue
            if has_los(points[label], other_point):
                parent_tree[other_label] = label
        for other_label, parent in list(parent_tree.items()):
            if parent == label and other_label != label:
                assign_parents_dfs(other_label)
    assign_parents_dfs('T')

    Ps: Dict[str, ndarray] = {}

    def calculate_P(p_label: str) -> None:
        if not p_label.startswith('P') or p_label in Ps:
            return
        if p_label not in parent_tree:
            return

        p_point = points[p_label]
        connected_Gs: List[ndarray] = []
        for r_label, r_point in points.items():
            if not r_label.startswith('R'):
                continue
            if not has_los(p_point, r_point):
                continue
            G = channel_matrix.get(p_point, r_point)
            if G is None:
                continue
            connected_Gs.append(G)

        if parent_tree[p_label] == 'T':
            H = channel_matrix.get(transmitter, p_point)
            if H is None:
                return
            N, K = H.shape
            P, _ = calculate_ris_reflection_matrice(K, N, len(connected_Gs), connected_Gs, H, eta, method='max_gain_fair')
            Ps[p_label] = P
            return

        P_chain: List[ndarray] = []
        C_chain: List[ndarray] = []
        prev_label = p_label
        curr_label = parent_tree[p_label]
        while curr_label != 'T':
            if not curr_label.startswith('P'):
                curr_label = parent_tree[curr_label]
                continue
            calculate_P(curr_label)
            if curr_label not in Ps:
                return
            C = channel_matrix.get(points[prev_label], points[curr_label])
            if C is None:
                return
            P_chain.insert(0, Ps[curr_label])
            C_chain.insert(0, C)
            prev_label = curr_label
            curr_label = parent_tree[curr_label]
        H = channel_matrix.get(transmitter, points[prev_label])
        if H is None:
            return
        P_prev = unify_ris_reflection_matrices(P_chain, C_chain)
        modified_Gs = [G @ P_prev @ C_chain[-1] for G in connected_Gs]
        N, K = H.shape
        P, _ = calculate_ris_reflection_matrice(K, N, len(connected_Gs), modified_Gs, H, eta, method='max_gain_fair')
        Ps[p_label] = P

    for p_label in points:
        calculate_P(p_label)

    return Ps


def _build_gp_channel_matrix(
    channel_matrix: ChannelMatrix,
    ris_point: Point,
    P: ndarray,
) -> ChannelMatrix:
    """Return a ChannelMatrix whose only populated source is `ris_point`, with
    each destination channel replaced by `G_dest @ P`. render_power_heatmap
    reads only the requested source, so other entries are unnecessary."""
    gp = ChannelMatrix()
    gp.situation_name = channel_matrix.situation_name
    gp.metadata = channel_matrix.metadata
    src_key = channel_matrix._point_to_key(ris_point)
    src_dests = channel_matrix.data.get(src_key, {})
    gp.data[src_key] = {dest_key: G_dest @ P for dest_key, G_dest in src_dests.items()}
    return gp


def configure_latex():
    """Configure matplotlib to use LaTeX for better text rendering."""
    try:
        plt.rcParams['text.usetex'] = True
        plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
        plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    except Exception:
        plt.rcParams['text.usetex'] = False

PathLoss = Literal['product', 'active']
path_loss_types: List[PathLoss] = ['product', 'active']


def calculate_distance(point_1: Point, point_2: Point) -> float:
    return np.sqrt((point_1['x'] - point_2['x'])**2 + (point_1['y'] - point_2['y'])**2)

class Grid:
    def __init__(self, grid_width: int, grid_height: int):
        self.grid = np.zeros((grid_height, grid_width))
    
    def __setitem__(self, point: Point, value: float):
        self.grid[int(point['y']), int(point['x'])] = value

    def __getitem__(self, point: Point) -> float:
        return self.grid[int(point['y']), int(point['x'])]
    
    def set_building(self, building: Building, value: float):
        """Set a rectangular region defined by a building to a specific value."""
        y_start = building['y']
        y_end = y_start + building['height']
        x_start = building['x']
        x_end = x_start + building['width']
        
        self.grid[y_start:y_end, x_start:x_end] = value

    def __array__(self):
        """Return the grid as a NumPy array for compatibility with np.savez"""
        return self.grid

T = TypeVar('T')
Graph = Dict[str, Dict[str, T]]
class Heatmap:
    width: int
    height: int
    resolution: float
    buildings: List[Building]
    # todo add the type of the points instead of relying on the name
    points: Dict[str, Point]
    grid_width: int
    grid_height: int
    M: int
    J: int
    grid: Grid
    stat_grids: Dict[str, Grid]
    distance_graph: Graph[float]
    channel_graph: Graph[np.ndarray]
    parent_tree: Dict[str, str]

class HeatmapGenerator(Heatmap):
    def __init__(self, situation: Situation, channel_matrix: ChannelMatrix):
        # TODO precheck that the situation data is ok (points outside the grid, ecc)

        self.situation = situation
        self.situation_name = situation['simulation_name']
        self.channel_matrix = channel_matrix
        self.width = situation['width']
        self.height = situation['height']
        self.resolution = situation['resolution']

        self.M = len(situation['ris_points'])
        self.J = len(situation['receivers'])
        
        # * Calculate grid dimensions based on resolution
        self.grid_width = int(self.width / self.resolution)
        self.grid_height = int(self.height / self.resolution)
        self.grid = Grid(self.grid_width, self.grid_height)
        self.buildings = situation['buildings']

        self.points = { 'T': situation['transmitter'] }
        for i, ris_point in enumerate(situation['ris_points']):
            self.points[f'P{i+1}'] = ris_point
        for i, receiver in enumerate(situation['receivers']):
            self.points[f'R{i+1}'] = receiver

        manual_yaws = situation.get('ris_orientations')
        if globals.get('disable_angle_attenuation', False):
            # Sanity-check toggle: behave as if ris_orientations were never set.
            manual_yaws = None
        self.ris_orientations: Dict[str, float | None] = {
            f'P{i+1}': (float(np.radians(manual_yaws[i])) if manual_yaws is not None else None)
            for i in range(len(situation['ris_points']))
        }
        self.show_orientations: bool = manual_yaws is not None

        self.distance_graph = {}
        self.channel_graph = {}
        for label in self.points.keys():
            self.distance_graph[label] = {}
            self.channel_graph[label] = {}
        for label, point in self.points.items():
            for other_label, other_point in self.points.items():
                if other_label in self.distance_graph[label]: continue
                elif other_label == label:
                    distance = 0
                elif line_intersects_building(self.buildings, point, other_point):
                    distance = np.inf
                else:
                    distance = calculate_distance(point, other_point)
                self.distance_graph[label][other_label] = distance
                self.distance_graph[other_label][label] = distance

        self.visualize(title=f'{situation['simulation_name']}', grid=self.grid, label='', show_receivers_values=False, vmax=0.0, vmin=0.0, show_heatmap=False) 

        result = self.check_ris_cycles()
        if result:
            raise ValueError("The RIS configuration contains cycles, or has orphan RIS, which is not allowed.")
        
        already_checked = set()
        self.parent_tree = { 'T': 'T' }
        def calculate_next_node_dfs(label: str):
            if label in already_checked: return True
            if label[0] == 'R': return True
            already_checked.add(label)
            dim_label = globals['N'] if label[0] == 'P' else globals['K']
            label_point = self.points[label]
            for p_label, _ in self.points.items():
                if p_label == label: continue
                if p_label[0] == 'R': continue
                distance = self.distance_graph[label][p_label]
                if distance != np.inf and p_label not in self.parent_tree:
                    self.parent_tree[p_label] = label
            for p_label, p_point in self.points.items():
                if p_label == label: continue
                distance = self.distance_graph[label][p_label]
                if distance == np.inf:
                    continue
                channel = self.channel_matrix.get(label_point, p_point)
                if channel is None:
                    raise Exception(f"Channel from {label} ({label_point['x']},{label_point['y']}) to {p_label} ({p_point['x']},{p_point['y']}) is None!")

                self.channel_graph[label][p_label] = channel
                calculate_next_node_dfs(p_label)
        calculate_next_node_dfs("T")

        self.chain_attens: Dict[str, float] = self._compute_chain_attenuations()
        self._prepare_csi_estimates()

        # todo remove
        # self.log_graphs()

        self.stat_grids = {
            'BER path loss product': Grid(self.grid_width, self.grid_height),
            'BER path loss active': Grid(self.grid_width, self.grid_height),
            'SNR path loss product': Grid(self.grid_width, self.grid_height),
            'SNR path loss active': Grid(self.grid_width, self.grid_height),
            'Diagonality path loss product': Grid(self.grid_width, self.grid_height),
            'Diagonality path loss active': Grid(self.grid_width, self.grid_height),
        }

        for building in self.buildings:
            grid_building: Building = {
                'x': int(self._meters_to_grid(building['x'])),
                'y': int(self._meters_to_grid(building['y'])),
                'width': int(self._meters_to_grid(building['width'])),
                'height': int(self._meters_to_grid(building['height'])),
            }

            # * Mark building area as NaN to exclude from heatmap
            self.grid.set_building(grid_building, np.nan)
            for grid in self.stat_grids.values():
                grid.set_building(grid_building, np.nan)


    def _meters_to_grid(self, f: float) -> float:
        """Convert meter coordinates to grid coordinates"""
        return f / self.resolution


    def _grid_to_meters(self, i: float) -> float:
        """Convert grid coordinates to meter coordinates (cell corner)"""
        return i * self.resolution

    def _grid_to_meters_center(self, i: float) -> float:
        """Convert grid coordinates to meter coordinates (cell center).

        Use this for intersection tests to avoid floating-point precision issues
        when cell corners fall exactly on building boundaries.
        """
        return i * self.resolution + (self.resolution / 2)

    def _point_grid_to_meters_center(self, point: Point) -> Point:
        """Convert grid point to meters using cell center."""
        return {
            'x': self._grid_to_meters_center(point['x']),
            'y': self._grid_to_meters_center(point['y'])
        }

    def _point_meters_to_grid(self, point: Point) -> Point:
        return {
            'x': self._meters_to_grid(point['x']),
            'y': self._meters_to_grid(point['y'])
        }
    
    def _point_grid_to_meters(self, point: Point) -> Point:
        return {
            'x': self._grid_to_meters(point['x']),
            'y': self._grid_to_meters(point['y'])
        }

    def log_graphs(self):
        for s_label, children in self.distance_graph.items():
            parent_info = f"\t(parent: {self.parent_tree[s_label]})" if s_label in self.parent_tree else ""
            print(f"{s_label}{parent_info}:")
            for e_label, distance in children.items():
                if s_label in self.channel_graph:
                    if e_label in self.channel_graph[s_label]:
                        channel_power = calculate_channel_power(self.channel_graph[s_label][e_label])
                        channel_shape = self.channel_graph[s_label][e_label].shape
                        channel_info = f"channel of shape {channel_shape} and power {channel_power}"
                    else: channel_info = f"self.channel_graph[{s_label}] does not have a link to [{e_label}]"
                else: channel_info = f"self.channel_graph does not have a link to [{s_label}]"
                print(f"\t{e_label}:\tdistance: {distance:.2f}\t{channel_info}")
    
    def check_ris_cycles(self) -> bool:
        already_checked = set()
        def check_next_nodes_dfs(label: str, from_label: str) -> bool:
            if label in already_checked: return True
            already_checked.add(label)
            for p_label, _ in self.points.items():
                if p_label == label: continue
                if p_label == from_label: continue
                if not p_label.startswith('P'): continue
                if self.distance_graph[label][p_label] == np.inf: continue
                if check_next_nodes_dfs(p_label, label): 
                    print(f"Found cycle: {p_label} went back to {label}")
                    return True
            return False
        result = check_next_nodes_dfs("T", "T")
        if len(already_checked) != self.M + 1: # include T in already_checked
            print(f"Not all RIS were visited: {len(already_checked)} != {self.M}")
            return True
        return result
    
    def _compute_chain_attenuations(self) -> Dict[str, float]:
        """Walk parent_tree once per RIS and accumulate cos³ for every RIS-incidence
        leg from T up to and including the RIS's own incoming side. The outgoing
        leg (to the rendered point) is the per-point `leaf_atten` and lives in
        process_point. Returns 1.0 for any RIS without a yaw set."""
        result: Dict[str, float] = {}
        for p_label in self.points:
            if not p_label.startswith('P'):
                continue
            atten = 1.0
            prev_label = p_label
            curr_label = self.parent_tree.get(p_label, 'T')
            while curr_label != 'T':
                if not curr_label.startswith('P'):
                    curr_label = self.parent_tree.get(curr_label, 'T')
                    continue
                yaw_prev = self.ris_orientations.get(prev_label)
                yaw_curr = self.ris_orientations.get(curr_label)
                if yaw_prev is not None:
                    atten *= ris_leg_atten(self.points[prev_label], self.points[curr_label], yaw_prev)
                if yaw_curr is not None:
                    atten *= ris_leg_atten(self.points[curr_label], self.points[prev_label], yaw_curr)
                prev_label = curr_label
                curr_label = self.parent_tree.get(curr_label, 'T')
            yaw_root = self.ris_orientations.get(prev_label)
            if yaw_root is not None:
                atten *= ris_leg_atten(self.points[prev_label], self.points['T'], yaw_root)
            result[p_label] = atten
        return result

    def _prepare_csi_estimates(self) -> None:
        """Draw the run's single imperfect-CSI realization (globals['csi_snr_db']).

        The controller estimates the channels once per coherence block and
        every per-symbol RIS configuration is computed from that same noisy
        estimate. The effective channels evaluated at the grid points always
        use the true channels. Perfect CSI (csi_snr_db None) keeps everything
        None so the existing code path is untouched.
        """
        snr_db = globals['csi_snr_db']
        self.csi_H: Dict[str, ndarray] | None = None
        self.csi_G: Dict[str, Dict[str, ndarray]] | None = None
        self.csi_C: Dict[Tuple[str, str], ndarray] | None = None
        if snr_db is None:
            return

        self.csi_H, self.csi_G, self.csi_C = {}, {}, {}
        for p_label in self.points:
            if p_label[0] != 'P':
                continue
            H = self.channel_graph['T'].get(p_label)
            if H is not None:
                self.csi_H[p_label] = add_csi_noise(H, snr_db)
            r_labels = [r for r in self.points
                        if r[0] == 'R' and self.distance_graph[p_label][r] != np.inf
                        and r in self.channel_graph.get(p_label, {})]
            self.csi_G[p_label] = {r: add_csi_noise(self.channel_graph[p_label][r], snr_db)
                                   for r in r_labels}

        for a_label, edges in self.channel_graph.items():
            if a_label[0] != 'P':
                continue
            for b_label, C in edges.items():
                if b_label[0] == 'P':
                    self.csi_C[(a_label, b_label)] = add_csi_noise(C, snr_db)

    def get_new_RIS_configurations(self):
        Ps: Dict[str, ndarray] = {}
        chain_to_last_P: Dict[str, ndarray] = {}
        normalitation_factor_for_chain_to_last_P: Dict[str, float] = {}

        def calculate_P(p_label):
            if p_label[0] != 'P': return
            if p_label in Ps: return

            connected_receivers: List[str] = []
            connected_receivers_channel_gain: List[ndarray] = []
            for r_label, r_point in self.points.items():
                if r_label[0] != 'R': continue
                distance = self.distance_graph[p_label][r_label]
                if distance == np.inf: continue
                connected_receivers.append(r_label)
                connected_receivers_channel_gain.append(self.channel_graph[p_label][r_label])

            # The controller computes P from its CSI (estimated channels when
            # a csi_mode is active); chain_to_last_P keeps the true channels.
            if self.csi_G is not None:
                estimated_Gs = [self.csi_G[p_label][r_label] for r_label in connected_receivers]
            else:
                estimated_Gs = connected_receivers_channel_gain

            if self.parent_tree[p_label] == 'T':
                H = self.channel_graph['T'][p_label]
                H_est = self.csi_H[p_label] if self.csi_H is not None else H
                P, _ = calculate_ris_reflection_matrice(globals['K'], globals['N'], len(connected_receivers), estimated_Gs, H_est, globals['eta'], method=globals['beamforming'])
                P = apply_phase_quantization(P, estimated_Gs, H_est)
                Ps[p_label] = P
                chain_to_last_P[p_label] = P @ H
                normalitation_factor_for_chain_to_last_P[p_label] = get_normalize_factor(H)
            else:
                P_chain: List[ndarray] = []
                C_chain: List[ndarray] = []
                C_chain_est: List[ndarray] = []
                prev_label = p_label
                curr_label = self.parent_tree[p_label]
                while curr_label != 'T':
                    if curr_label[0] != 'P':
                        curr_label = self.parent_tree[curr_label]
                        continue
                    calculate_P(curr_label)
                    P = Ps[curr_label]
                    C = self.channel_graph[prev_label][curr_label]
                    C_est = (self.csi_C.get((prev_label, curr_label), C)
                             if self.csi_C is not None else C)
                    P_chain.insert(0, P)
                    C_chain.insert(0, C)
                    C_chain_est.insert(0, C_est)
                    prev_label = curr_label
                    curr_label = self.parent_tree[curr_label]
                H = self.channel_graph['T'][prev_label]
                H_est = self.csi_H.get(prev_label, H) if self.csi_H is not None else H
                P_prev = unify_ris_reflection_matrices(P_chain, C_chain)
                P_prev_est = unify_ris_reflection_matrices(P_chain, C_chain_est)
                modified_Gs = [G @ P_prev_est @ C_chain_est[-1] for G in estimated_Gs]
                P, _ = calculate_ris_reflection_matrice(globals['K'], globals['N'], len(connected_receivers), modified_Gs, H_est, globals['eta'], method=globals['beamforming'])
                P = apply_phase_quantization(P, modified_Gs, H_est)
                Ps[p_label] = P
                chain_to_last_P[p_label] = P_prev @ C_chain[-1] @ P @ H
                normalitation_factor_for_chain_to_last_P[p_label] = get_normalize_factor(H)
                for C in C_chain:
                    normalitation_factor_for_chain_to_last_P[p_label] *= get_normalize_factor(C)

        for p_label, p_point in self.points.items():
            calculate_P(p_label)

        return Ps, chain_to_last_P, normalitation_factor_for_chain_to_last_P

    def precompute_ris_configurations(self, num_symbols: int) -> None:
        """Pre-compute num_symbols RIS configurations once.

        The Ps, chain_to_last_P, and norm_factors returned by
        get_new_RIS_configurations() depend only on labeled-point channels
        (T, P*, R*) and the random vector a, not on the grid point.
        Previously process_point recomputed them per (point, symbol),
        wasting num_points × num_symbols calls when num_symbols suffice.
        Stacks into (num_symbols, ...) arrays per RIS for fast vectorized
        access from process_point's symbol loop.
        """
        per_symbol_chain: List[Dict[str, ndarray]] = []
        per_symbol_norm: List[Dict[str, float]] = []
        if parallel_processing:
            n_processes = min(cpu_count(), max_cpu_count)
            print(f"Pre-computing RIS configurations using {n_processes} CPU cores.")
            with Pool(processes=n_processes,
                      initializer=_worker_init,
                      initargs=(self,)) as pool:
                for chain_to_last_P, norm_factors in tqdm(
                        pool.imap(_worker_precompute_symbol, range(num_symbols)),
                        total=num_symbols,
                        desc="Pre-computing RIS configurations"):
                    per_symbol_chain.append(chain_to_last_P)
                    per_symbol_norm.append(norm_factors)
        else:
            for _ in tqdm(range(num_symbols), desc="Pre-computing RIS configurations"):
                _, chain_to_last_P, norm_factors = self.get_new_RIS_configurations()
                per_symbol_chain.append(chain_to_last_P)
                per_symbol_norm.append(norm_factors)

        p_labels = sorted({lbl for d in per_symbol_chain for lbl in d.keys()})
        self.chain_to_last_P_stack: Dict[str, ndarray] = {}
        self.norm_factors_stack: Dict[str, ndarray] = {}
        for lbl in p_labels:
            sample_PH = next(d[lbl] for d in per_symbol_chain if lbl in d)
            stack = np.zeros((num_symbols,) + sample_PH.shape, dtype=sample_PH.dtype)
            norm_stack = np.zeros(num_symbols, dtype=np.float64)
            for n, (d, nd) in enumerate(zip(per_symbol_chain, per_symbol_norm)):
                if lbl in d:
                    stack[n] = d[lbl]
                    norm_stack[n] = nd[lbl]
            self.chain_to_last_P_stack[lbl] = stack
            self.norm_factors_stack[lbl] = norm_stack

    def _actor_yaw(self, label: str) -> float | None:
        """Yaw (radians) for a named actor (T, P*, R*) for arrow rendering."""
        if not self.show_orientations:
            return None
        point = self.points[label]
        ris_points = [self.points[k] for k in self.points if k.startswith('P')]
        receivers = [self.points[k] for k in self.points if k.startswith('R')]
        transmitter = self.points['T']

        def first_visible_ris() -> Point | None:
            for rp in ris_points:
                if not line_intersects_building(self.buildings, point, rp):
                    return rp
            return ris_points[0] if ris_points else None

        if label == 'T':
            target = first_visible_ris() or (receivers[0] if receivers else None)
            if target is None:
                return None
            return calculate_orientation(point, target)[0]
        if label.startswith('R'):
            target = first_visible_ris() or transmitter
            return calculate_orientation(point, target)[0]
        if label.startswith('P'):
            ris_index = int(label[1:]) - 1
            return resolve_ris_yaw(self.situation, ris_index, point, transmitter, receivers)
        return None

    def _save_colorbar_legend(self, title: str, cmap='viridis', vmin=None, vmax=None, label='BER', orientation='horizontal'):
        """
        Save a standalone colorbar legend as a separate file.

        Args:
            title: Title for the file
            cmap: Matplotlib colormap name
            vmin: Minimum value for the color scale
            vmax: Maximum value for the color scale
            label: Label for the colorbar
            orientation: 'horizontal' or 'vertical'
        """
        legend_filename = f"{results_folder_pdf}/{label} legend_{orientation}.pdf"

        configure_latex()

        fig = plt.figure(figsize=(6, 1) if orientation == 'horizontal' else (1.5, 6))
        rect = (0.1, 0.4, 0.8, 0.3) if orientation == 'horizontal' else (0.3, 0.1, 0.3, 0.8)
        ax = fig.add_axes(rect=rect)

        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
        cb = plt.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=ax,
            orientation=orientation,
        )

        try:
            plt.savefig(legend_filename, dpi=300, format='pdf', bbox_inches='tight')
            print(f"Saved {legend_filename}")
        except RuntimeError as e:
            if "latex could not be found" in str(e):
                print(f"Warning: LaTeX rendering failed, retrying with default font for {legend_filename}")
                plt.close(fig)
                plt.rcParams['text.usetex'] = False
                self._save_colorbar_legend(title, cmap, vmin, vmax, label, orientation)
                return
            else:
                print('Could not print the image - the data was still saved')
                raise
        plt.close(fig)
    
    def visualize(self, grid: Grid, title: str, cmap='viridis', show_buildings=True, show_points=True, point_color='white', vmin: float | None = None, vmax: float | None = None, log_scale=False, label='BER', show_receivers_values=False, show_heatmap=True, show_legend=False):
        """
        Visualize the ber_heatmap with optional building outlines and points of interest.

        Args:
            cmap: Matplotlib colormap name
            show_buildings: Whether to show building outlines
            show_points: Whether to show points of interest
            point_color: Color for the points
            vmin: Minimum value for the color scale
            vmax: Maximum value for the color scale
            log_scale: Whether to use log scale for color scale
            label: Label for the color
            show_receivers_values: Whether to show values at receiver points
            show_heatmap: Whether to show the heatmap values and legend
            """
        os.makedirs(results_folder_pdf, exist_ok=True)
        os.makedirs(results_folder_data, exist_ok=True)

        configure_latex()

        figure = plt.figure(figsize=(10, 8))

        if log_scale and show_heatmap:
            # * Add small offset to zero values before taking log
            grid_for_log = np.copy(grid)
            grid_for_log[grid_for_log == 0] = 1e-10
            masked_grid = np.ma.masked_invalid(np.log10(grid_for_log))
            title += ' (log scale)'
        else:
            masked_grid = np.ma.masked_invalid(grid)

        # ! changed from list to tuple, since otherwise error
        extent = (0, self.width, 0, self.height)

        if show_heatmap:
            plt.imshow(masked_grid, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax, extent=extent)
            if not show_legend:
                self._save_colorbar_legend(title, cmap=cmap, vmin=vmin, vmax=vmax, label=label, orientation='horizontal')
                self._save_colorbar_legend(title, cmap=cmap, vmin=vmin, vmax=vmax, label=label, orientation='vertical')
            if show_legend:
                plt.colorbar(label=label, orientation='vertical')
        else:
            plt.imshow(np.ones_like(masked_grid), cmap='Greys', origin='lower', vmin=0, vmax=1, extent=extent, alpha=0.1)

        if show_buildings:
            for building in self.buildings:
                # x, y, w, h = building
                x = building['x']
                y = building['y']
                w = building['width']
                h = building['height']
                x_array = [x, x+w, x+w, x, x]
                y_array = [y, y, y+h, y+h, y]
                plt.plot(x_array, y_array,'r-', linewidth=2)

        if show_points and self.points:
            c = 0.5 * self.resolution
            for label, point in self.points.items():
                actor_key = label
                x = point['x']
                y = point['y']
                if label[0] == 'R' and show_receivers_values and show_heatmap:
                    grid_point = self._point_meters_to_grid(point)
                    value = grid[grid_point]
                    if log_scale and value > 0:
                        value = np.log10(value)
                    label += f" ({value:.2f})"
                plt.plot(x + c, y + c, 'o', color=point_color, markersize=6)
                plt.text(x + 2 * c, y + 2 * c, label, color=point_color, fontweight=1000, fontsize=20, bbox=dict(pad=0.2, boxstyle='round',  lw=0, ec=None, fc='black', alpha=0.3))

                yaw = self._actor_yaw(actor_key)
                if yaw is not None:
                    arrow_len = max(1.5, 1.5 * self.resolution)
                    plt.annotate(
                        '',
                        xy=(x + c + arrow_len * np.cos(yaw), y + c + arrow_len * np.sin(yaw)),
                        xytext=(x + c, y + c),
                        arrowprops=dict(arrowstyle='->', color=point_color, lw=1.5),
                    )
            # * plot a line between all points if the lines is not crossing a building
            for label1, point_1 in self.points.items():
                x1 = point_1['x']
                y1 = point_1['y']
                for label2, point_2 in self.points.items():
                    x2 = point_2['x']
                    y2 = point_2['y']
                    if label1 == label2: continue
                    if label1[0] == 'R' and label2[0] == 'R': continue
                    if line_intersects_building(self.buildings, point_1, point_2): continue
                    plt.plot([x1 + c, x2 + c], [y1 + c, y2 + c], '--', alpha=0.5, color=point_color)

        plt.rc('font', **{'size': 22})
        fontsize = 35
        plt.grid(True)
        # plt.title(title)
        plt.xlabel('$x$ [m]', fontsize=fontsize)
        plt.ylabel('$y$ [m]', fontsize=fontsize)
        plt.xticks(fontsize = fontsize)
        plt.yticks(fontsize = fontsize)
        ax = plt.gca()
        ax.xaxis.set_major_locator(plt.MultipleLocator(5))
        ax.yaxis.set_major_locator(plt.MultipleLocator(5))
        # Remove duplicate zero label from Y axis
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: '' if t == 0 else f'{int(t)}'))

        try:
            plt.savefig(f"{results_folder_pdf}/{title}.pdf", dpi=300, format='pdf', bbox_inches='tight')
            print(f"Saved {results_folder_pdf}/{title}.pdf")
        except RuntimeError as e:
            if "latex could not be found" in str(e):
                print(f"Warning: LaTeX rendering failed, retrying with default font for {title}.pdf")
                plt.close(figure)
                plt.rcParams['text.usetex'] = False
                self.visualize(grid=grid, title=title, cmap=cmap, show_buildings=show_buildings,
                             show_points=show_points, point_color=point_color, vmin=vmin, vmax=vmax,
                             log_scale=log_scale, label=label, show_receivers_values=show_receivers_values,
                             show_heatmap=show_heatmap, show_legend=show_legend)
                return
            else:
                raise
        plt.close(figure)

def can_point_receive_signal(ber_heatmap: HeatmapGenerator, point_grid: Point) -> bool:
    point: Point = ber_heatmap._point_grid_to_meters_center(point_grid)
    can_receive_signal = False
    for label, heatmap_point in ber_heatmap.points.items():
        if label[0] == 'R':
            continue
        if line_intersects_building(ber_heatmap.buildings, point, heatmap_point):
            continue
        if calculate_distance(point, heatmap_point) == np.inf:
            continue
        can_receive_signal = True
    return can_receive_signal

empty_ber: Dict[PathLoss, float] = {
    'product': np.nan, 
    'active': np.nan,
}
empty_snr: Dict[str, float] = {
    'product': np.nan,
    'active': np.nan,
    'T': np.nan
}
empty_diag: Dict[PathLoss, float] = {
    'product': np.nan,
    'active': np.nan,
}

def process_point(ber_heatmap: HeatmapGenerator, point_grid: Point) -> Tuple[
    Dict[PathLoss, float],
    Dict[str, float],
    Dict[PathLoss, float],
    str | None
]:
    is_building = np.isnan(ber_heatmap.grid[point_grid])
    if is_building: return empty_ber, empty_snr, empty_diag, None
    if not can_point_receive_signal(ber_heatmap, point_grid): return empty_ber, empty_snr, empty_diag, None

    point: Point = ber_heatmap._point_grid_to_meters(point_grid)
    point_center: Point = ber_heatmap._point_grid_to_meters_center(point_grid)

    unique_seed = (int(time.time() * 1000000) % (2**32) + os.getpid() * 1000 + int(point['y'] * 100 + point['x'])) % (2**32)
    np.random.seed(unique_seed)

    distance_from: Dict[str, float] = {}
    channel_gain_from: Dict[str, np.ndarray] = {}
    point_label: str | None = None
    for label, heatmap_point in ber_heatmap.points.items():
        if heatmap_point['x'] == point['x'] and heatmap_point['y'] == point['y'] and label[0] != 'P':
            point_label = label
            break
    if point_label: 
        distance_from = ber_heatmap.distance_graph[point_label]
        for label in ber_heatmap.channel_graph.keys():
            if label[0] == 'R': 
                continue
            if point_label in ber_heatmap.channel_graph[label]:
                channel_gain_from[label] = ber_heatmap.channel_graph[label][point_label]
    else:
        for label, heatmap_point in ber_heatmap.points.items():
            if line_intersects_building(ber_heatmap.buildings, point_center, heatmap_point):
                distance_from[label] = np.inf
            else:
                distance_from[label] = calculate_distance(point, heatmap_point)
            if label[0] == 'R': 
                continue
            if distance_from[label] == np.inf:
                continue
            channel = ber_heatmap.channel_matrix.get(heatmap_point, point)
            if channel is None:
                continue
            channel_gain_from[label] = channel

    if not channel_gain_from:
        return empty_ber, empty_snr, empty_diag, point_label

    # ! mean_power is used only to set the BER as np.nan
    # ! power_from_Ps is not useful

    B = channel_gain_from.get('T', np.zeros((globals['K'], globals['K']), dtype=complex))

    # Skip if this point is a RIS position
    if point_label is not None and point_label[0] == 'P':
        return empty_ber, empty_snr, empty_diag, point_label

    num_symbols = globals['num_symbols']
    has_direct_path = distance_from['T'] != np.inf

    total_attens: Dict[str, float] = {}
    for p_label in ber_heatmap.points.keys():
        if p_label[0] != 'P':
            continue
        if distance_from.get(p_label, np.inf) == np.inf:
            continue
        if p_label not in channel_gain_from:
            continue
        yaw_p = ber_heatmap.ris_orientations.get(p_label)
        leaf_atten = (
            ris_leg_atten(ber_heatmap.points[p_label], point, yaw_p)
            if yaw_p is not None else 1.0
        )
        total_attens[p_label] = ber_heatmap.chain_attens[p_label] * leaf_atten

    errors: Dict[PathLoss, int] = {'product': 0, 'active': 0}
    snr_accum: Dict[PathLoss, float] = {'product': 0.0, 'active': 0.0}
    snr_count: Dict[PathLoss, int] = {'product': 0, 'active': 0}
    diag_accum: Dict[PathLoss, float] = {'product': 0.0, 'active': 0.0}
    diag_count: Dict[PathLoss, int] = {'product': 0, 'active': 0}
    snr_T_accum = 0.0
    snr_T_count = 0

    for n in range(num_symbols):
        effective_channel: Dict[PathLoss, ndarray] = {
            'product': np.zeros((globals['K'], globals['K']), dtype=complex),
            'active': np.zeros((globals['K'], globals['K']), dtype=complex)
        }

        for p_label, total_atten in total_attens.items():
            F = channel_gain_from[p_label]
            PH = ber_heatmap.chain_to_last_P_stack[p_label][n]
            norm_p = ber_heatmap.norm_factors_stack[p_label][n]
            effective_channel['product'] += total_atten * (F @ PH)
            effective_channel['active'] += total_atten * (F @ (PH * norm_p))

        # Diagonality of the RIS effective channel (direct path B excluded):
        # fraction of channel power on the diagonal, 1.0 = perfectly diagonal.
        for path_loss in path_loss_types:
            ch = effective_channel[path_loss]
            total_power = np.sum(np.abs(ch) ** 2)
            if total_power > 0:
                diag_accum[path_loss] += np.sum(np.abs(np.diag(ch)) ** 2) / total_power
                diag_count[path_loss] += 1

        if globals['use_noise_floor']:
            noise_floor = create_random_noise_vector_from_noise_floor(globals['K'])
            noise: Dict[PathLoss, ndarray] = {pl: noise_floor for pl in path_loss_types}
        else:
            noise = {}
            for path_loss in path_loss_types:
                power_ref = calculate_channel_power(B) if has_direct_path else calculate_channel_power(effective_channel[path_loss])
                noise[path_loss] = create_random_noise_vector_from_snr(globals['K'], globals['snr_db'], power_ref)

        for path_loss in path_loss_types:
            if has_direct_path:
                errors[path_loss] += simulate_ssk_transmission_direct(globals['K'], B, effective_channel[path_loss], noise[path_loss], globals['Pt_dbm'])
            else:
                errors[path_loss] += simulate_ssk_transmission_reflection(globals['K'], effective_channel[path_loss], noise[path_loss], globals['Pt_dbm'])

        for path_loss in path_loss_types:
            noise_power = calculate_signal_power(noise[path_loss])
            if noise_power <= 0:
                continue
            total_channel = (B + effective_channel[path_loss]) if has_direct_path else effective_channel[path_loss]
            signal_power = calculate_signal_power_from_channel_using_ssk(globals['K'], total_channel, globals['Pt_dbm'])
            if signal_power > 0:
                snr_accum[path_loss] += 10 * np.log10(signal_power / noise_power)
                snr_count[path_loss] += 1
        if has_direct_path:
            noise_power = calculate_signal_power(noise['product'])
            if noise_power > 0:
                power_T = calculate_signal_power_from_channel_using_ssk(globals['K'], B, globals['Pt_dbm'])
                if power_T > 0:
                    snr_T_accum += 10 * np.log10(power_T / noise_power)
                    snr_T_count += 1

    ber = {pl: errors[pl] / num_symbols for pl in path_loss_types}
    snr: Dict[str, float] = {
        pl: (snr_accum[pl] / snr_count[pl]) if snr_count[pl] > 0 else np.nan
        for pl in path_loss_types
    }
    snr['T'] = (snr_T_accum / snr_T_count) if snr_T_count > 0 else np.nan
    diag: Dict[PathLoss, float] = {
        pl: (diag_accum[pl] / diag_count[pl]) if diag_count[pl] > 0 else np.nan
        for pl in path_loss_types
    }
    return ber, snr, diag, point_label


def strip_heatmap_for_persist(ber_heatmap: "HeatmapGenerator") -> "HeatmapGenerator":
    """Shallow copy with the fields that are never read back removed.

    channel_matrix is rebound from its own file on reload; the RIS stacks are
    compute-only. Kept as one helper so heatmap.py and compress_heatmap_npz.py
    agree on what is redundant.
    """
    copied = copy.copy(ber_heatmap)
    copied.channel_matrix = None
    for attr in ('chain_to_last_P_stack', 'norm_factors_stack'):
        if hasattr(copied, attr):
            delattr(copied, attr)
    return copied


def visualize_ber_maps(ber_heatmap: HeatmapGenerator, title: str) -> None:
    """Render the two BER PDFs (fixed 0..0.5 scale, shared legend files).

    Also used by regenerate_pdfs.py to re-render existing results,
    guaranteeing identical output without re-simulation.
    """
    ber_heatmap.visualize(title=f"{title} - BER path loss product", grid=ber_heatmap.stat_grids['BER path loss product'], vmin=0.0, vmax=0.5, label='BER', show_receivers_values=True, show_legend=False)
    ber_heatmap.visualize(title=f"{title} - BER path loss active", grid=ber_heatmap.stat_grids['BER path loss active'], vmin=0.0, vmax=0.5, label='BER', show_receivers_values=True, show_legend=False)


def visualize_snr_maps(ber_heatmap: HeatmapGenerator, title: str) -> None:
    """Render the SNR PDFs, in two styles per path loss model:

    - "SNR path loss {product,active}": fixed 0..100 dB scale, shared
      legend files;
    - "SNR dynamic path loss {product,active}": afmhot (black = low SNR) with
      the color scale fitted to the 2-98 percentile of the data and an
      embedded colorbar, keeping visible the destructive nulls / shadow cones
      that the fixed scale flattens away.

    Also used by regenerate_pdfs.py to re-render existing results,
    guaranteeing identical output without re-simulation.
    """
    def _fitted_range(grid: Grid) -> tuple[float, float] | None:
        """2-98 percentile range of the finite grid values (None if empty/flat)."""
        vals = np.asarray(grid.grid, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        lo, hi = np.percentile(vals, [2, 98])
        return (float(lo), float(hi)) if hi > lo else None

    snr_product = ber_heatmap.stat_grids['SNR path loss product']
    snr_active = ber_heatmap.stat_grids['SNR path loss active']

    ber_heatmap.visualize(title=f"{title} - SNR path loss product", grid=snr_product, cmap='afmhot', label='SNR', show_receivers_values=True, show_legend=False, vmin=0.0, vmax=100.0)
    ber_heatmap.visualize(title=f"{title} - SNR path loss active", grid=snr_active, cmap='afmhot', label='SNR', show_receivers_values=True, show_legend=False, vmin=0.0, vmax=100.0)

    product_range = _fitted_range(snr_product)
    if product_range is not None:
        ber_heatmap.visualize(title=f"{title} - SNR dynamic path loss product", grid=snr_product, cmap='afmhot', vmin=product_range[0], vmax=product_range[1], label='SNR', show_receivers_values=True, show_legend=True)

    active_range = _fitted_range(snr_active)
    if active_range is not None:
        ber_heatmap.visualize(title=f"{title} - SNR dynamic path loss active", grid=snr_active, cmap='afmhot', vmin=active_range[0], vmax=active_range[1], label='SNR', show_receivers_values=True, show_legend=True)


def ber_heatmap_reflection_simulation(
        situation: Situation
):
    # force_recompute = situation['force_recompute']
    width = situation['width']
    height = situation['height']
    buildings = situation['buildings']
    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']

    M = len(ris_points)
    J = len(receivers)

    print(f"N simulations per point: {globals['num_symbols']}")

    os.makedirs(results_folder, exist_ok=True)
    title = f'{situation['simulation_name']} (K = {globals['K']}, N = {globals['N']})'
    data_filename = f"{results_folder_data}/{title}.npz"
    data_already_present = os.path.exists(data_filename) and not situation['force_recompute']

    channel_matrix = load_or_create_channel_matrix(situation)

    os.makedirs(results_folder_pdf, exist_ok=True)
    if globals['render_power_pdfs']:
        power_vmin, power_vmax = -100.0, -20.0
        power_sources = ['T'] + [f'P{i+1}' for i in range(len(ris_points))]
        for src in power_sources:
            render_power_heatmap(
                channel_matrix, situation, source=src,
                save_path=f"{results_folder_pdf}/{title} - Power from {src}.pdf",
                title=(fr"$|H|$ from {src}" if src == 'T'
                       else fr"$|G \cdot I|$ from {src} (no diagonalization, $P = I$)"),
                vmin=power_vmin, vmax=power_vmax,
            )

        chain_Ps = _compute_chain_Ps(channel_matrix, situation, globals['eta'])
        for i, ris_point in enumerate(ris_points):
            p_label = f'P{i+1}'
            if p_label not in chain_Ps:
                print(f"⚠ Skipping GP plot for {p_label}: no chain to T or missing channels")
                continue
            gp_matrix = _build_gp_channel_matrix(channel_matrix, ris_point, chain_Ps[p_label])
            render_power_heatmap(
                gp_matrix, situation, source=p_label,
                save_path=f"{results_folder_pdf}/{title} - GP from {p_label}.pdf",
                title=fr"$|G \cdot P|$ from {p_label} (post-diagonalization, max-gain-fair $P$)",
                vmin=power_vmin, vmax=power_vmax,
            )

    if not data_already_present:
        ber_heatmap = HeatmapGenerator(situation, channel_matrix)
        ber_heatmap.precompute_ris_configurations(globals['num_symbols'])

        points_list: List[Point] = []
        for y in range(ber_heatmap.grid_height):
            for x in range(ber_heatmap.grid_width):
                point: Point = {
                    'y': y, 'x': x
                }
                og_point: Point = ber_heatmap._point_grid_to_meters(point)
                if is_point_inside_building(og_point, ber_heatmap.buildings): continue
                if og_point in ris_points: continue
                points_list.append(point)

        if parallel_processing:
            n_processes = min(cpu_count(), max_cpu_count)
            print(f"Using {n_processes} CPU cores.")
            with Pool(processes=n_processes,
                      initializer=_worker_init,
                      initargs=(ber_heatmap,)) as pool:
                results = list(tqdm(
                    pool.imap(_worker_process_point, points_list),
                    total=len(points_list),
                    desc="Processing grid points"
                ))
        else:
            print("Parallel processing is disabled. Processing grid points sequentially.")
            _worker_init(ber_heatmap)
            results = []
            for point in tqdm(points_list, desc="Processing grid points"):
                results.append(_worker_process_point(point))

        for res in results:
            if res == None: continue
            point, ber, snr, diag, point_label = res
            ber_heatmap.stat_grids['BER path loss product'][point] = ber['product']
            ber_heatmap.stat_grids['BER path loss active'][point] = ber['active']

            ber_heatmap.stat_grids['SNR path loss product'][point] = snr['product']
            ber_heatmap.stat_grids['SNR path loss active'][point] = snr['active']

            ber_heatmap.stat_grids['Diagonality path loss product'][point] = diag['product']
            ber_heatmap.stat_grids['Diagonality path loss active'][point] = diag['active']

        ber_heatmap_to_save = strip_heatmap_for_persist(ber_heatmap)
        np.savez_compressed(
            data_filename,
            globals=np.array([globals], dtype=object),
            ber_heatmap=np.array([ber_heatmap_to_save], dtype=object)
        )
        print(f"Saved data to {data_filename}")
    else:
        print(f"Loading existing data from {data_filename}")
        loaded_data = np.load(data_filename, allow_pickle=True)
        loaded_globals = loaded_data['globals'].item()
        ber_heatmap: HeatmapGenerator = loaded_data['ber_heatmap'].item()

        ber_heatmap.channel_matrix = channel_matrix

        if loaded_globals['K'] != globals['K'] or loaded_globals['N'] != globals['N'] or loaded_globals['num_symbols'] != globals['num_symbols']:
            print("Warning: Loaded data has different parameters than current globals")
            print(f"Loaded: K={loaded_globals['K']}, N={loaded_globals['N']}, num_symbols={loaded_globals['num_symbols']}")
            print(f"Current: K={globals['K']}, N={globals['N']}, num_symbols={globals['num_symbols']}")

        print(f"Successfully loaded data with {ber_heatmap.width}x{ber_heatmap.height} grid")

    for y in range(ber_heatmap.grid_height):
        for x in range(ber_heatmap.grid_width):
            point: Point = {
                'y': y, 'x': x
            }
            if can_point_receive_signal(ber_heatmap, point): continue
            is_building = np.isnan(ber_heatmap.grid[point])
            if is_building: continue
            # for unreachable points, set the ber to nan
            # todo this is a fix for an old, long generation that put zero instead. Will remove
            ber_heatmap.stat_grids['BER path loss product'][point] = np.nan
            ber_heatmap.stat_grids['BER path loss active'][point] = np.nan

            ber_heatmap.stat_grids['SNR path loss product'][point] = np.nan
            ber_heatmap.stat_grids['SNR path loss active'][point] = np.nan

            if 'Diagonality path loss product' in ber_heatmap.stat_grids:
                ber_heatmap.stat_grids['Diagonality path loss product'][point] = np.nan
                ber_heatmap.stat_grids['Diagonality path loss active'][point] = np.nan


    visualize_ber_maps(ber_heatmap, title)
    visualize_snr_maps(ber_heatmap, title)

    if 'Diagonality path loss product' in ber_heatmap.stat_grids:
        ber_heatmap.visualize(title=f"{title} - Diagonality path loss product", grid=ber_heatmap.stat_grids['Diagonality path loss product'], vmin=0.0, vmax=1.0, label='Diagonality', show_receivers_values=True, show_legend=False)
        ber_heatmap.visualize(title=f"{title} - Diagonality path loss active", grid=ber_heatmap.stat_grids['Diagonality path loss active'], vmin=0.0, vmax=1.0, label='Diagonality', show_receivers_values=True, show_legend=False)
    

def main():
    # Parse CLI arguments and update globals BEFORE any globals usage
    args = parse_args()
    update_globals_from_args(args)
    
    # Compute results folders with updated globals
    global results_folder, results_folder_pdf, results_folder_data
    results_folder, results_folder_pdf, results_folder_data = compute_results_folders()
    
    begin_time = time.perf_counter()
    for situation in situations:
        if not situation['calculate']: continue
        start_time = time.perf_counter()

        ber_heatmap_reflection_simulation(situation)

        end_time = time.perf_counter()
        print(f"{situation['simulation_name']} simulation took {end_time - start_time:.2f} seconds for {globals['num_symbols']} symbols with K={globals['K']}, N={globals['N']}\n\n")
    end_time = time.perf_counter()
    print(f"Total time taken: {end_time - begin_time:.2f} seconds for {globals['num_symbols']} symbols with K={globals['K']}, N={globals['N']}")

if __name__ == "__main__":
    main()

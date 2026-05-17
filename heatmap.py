import argparse
import glob
import os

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
  compute_null_space_basis,
  batch_generate_p_vectors
)
from ber import (
    simulate_ssk_transmission_reflection,
    simulate_ssk_transmission_direct,
    simulate_ssk_batch_direct,
    simulate_ssk_batch_reflection,
    simulate_ssk_batch_ris
)
from noise_power_utils import (
    calculate_channel_power,
    calculate_signal_power,
    create_random_noise_vector_from_noise_floor,
    create_random_noise_vector_from_snr,
    create_batch_noise_from_noise_floor,
    create_batch_noise_from_snr
)
from heatmap_utils import (
    calculate_signal_power_from_channel_using_ssk,
    calculate_free_space_path_loss,
    calculate_mimo_channel_gain,
    line_intersects_building,
    is_point_inside_building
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


def ris_leg_atten(ris_point: Point, other_point: Point, ris_yaw: float) -> float:
    c = max(cos_incidence(ris_point, other_point, ris_yaw), 0.0)
    return float(np.sqrt(c ** 3))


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


def compute_results_folders() -> Tuple[str, str, str]:
    """Compute results folder paths based on current globals."""
    prefix = "sionna" if globals['sionna_channels_path'] else "stochastic"
    results_folder = (
        f'./heatmap/{prefix}_K{globals["K"]}_N{globals["N"]}_symbols{globals["num_symbols"]}_eta{int(globals["eta"]*100)}'
        f'_Pt{int(globals["Pt_dbm"])}dBm'
        f'{"_noise_floor" if globals["use_noise_floor"] else f"_fixed_snr{globals["snr_db"]}dB"}'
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

globals: Globals = {
    'K': 4,
    'N': 36,
    'eta': 0.9,
    'num_symbols': 10000,
    'use_noise_floor': True,
    'Pt_dbm': 0.0,
    'snr_db': 10,
    'sionna_channels_path': None,
}

# Results folders will be computed in main() after CLI argument parsing
results_folder = ''
results_folder_pdf = ''
results_folder_data = ''

max_cpu_count = 100
parallel_processing = True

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
        # Look for Sionna channels in the specified path
        # The filename includes K, N, max_depth, los parameters
        # We search for any file matching the pattern for this situation
        pattern = os.path.join(
            globals['sionna_channels_path'],
            f'sionna_channels_{simulation_name}_K{globals["K"]}_N{globals["N"]}*.npz'
        )
        matching_files = glob.glob(pattern)
        
        if matching_files:
            filepath = matching_files[0]  # Use the first match
            try:
                print(f"Loading Sionna channel matrix from {filepath}...")
                data = np.load(filepath, allow_pickle=True)
                channel_matrix: ChannelMatrix = data['channel_matrix'].item()

                if (channel_matrix.metadata['K'] == globals['K'] and
                    channel_matrix.metadata['N'] == globals['N'] and
                    channel_matrix.metadata['resolution'] == situation['resolution']):
                    print(f"✓ Loaded Sionna channels for '{simulation_name}'")
                    _fill_missing_special_channels(channel_matrix, situation)
                    return channel_matrix
                else:
                    print(f"⚠ Metadata mismatch for '{simulation_name}', generating random channels")
                    print(f"   Expected: K={globals['K']}, N={globals['N']}, resolution={situation['resolution']}")
                    print(f"   Found: K={channel_matrix.metadata['K']}, N={channel_matrix.metadata['N']}, resolution={channel_matrix.metadata['resolution']}")
            except Exception as e:
                print(f"⚠ Failed to load Sionna channels: {e}")
                print("Generating random channels")
        else:
            print(f"⚠ No Sionna channel files found matching pattern: {pattern}")
            print("Generating random channels")

    print(f"Creating random channel matrix for '{simulation_name}'...")
    channel_matrix = _create_random_channel_matrix(situation)
    print(f"✓ Created random channel matrix")
    return channel_matrix

def _fill_missing_special_channels(channel_matrix: ChannelMatrix, situation: Situation) -> None:
    """Fill missing T→P, T→R, P→P, P→R channels with random generation.

    Receivers are never signal sources in this system (DFS in HeatmapGenerator
    stops at R*), so R→* pairs are intentionally skipped.
    """
    K = globals['K']
    N = globals['N']
    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']
    buildings = situation['buildings']

    labeled = [('T', transmitter, K)]
    for i, p in enumerate(ris_points):
        labeled.append((f'P{i+1}', p, N))
    for i, r in enumerate(receivers):
        labeled.append((f'R{i+1}', r, K))

    filled = 0
    for src_label, src_point, dim_src in labeled:
        if src_label[0] == 'R':
            continue
        for dst_label, dst_point, dim_dst in labeled:
            if src_label == dst_label:
                continue
            if line_intersects_building(buildings, src_point, dst_point):
                continue
            if channel_matrix.has_channel(src_point, dst_point):
                continue
            distance = calculate_distance(src_point, dst_point)
            channel = calculate_mimo_channel_gain(distance, dim_src, dim_dst)
            channel_matrix.set(src_point, dst_point, channel)
            filled += 1
            print(f"  ⚠ Missing channel {src_label}→{dst_label} filled with random gain")
    if filled:
        print(f"✓ Filled {filled} missing special-point channel(s) with random generation")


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

    def compute_grid_channels(point: Point):
        """Compute all channels from source points to a single grid point."""
        channels: List[Tuple[Point, Point, ndarray]] = []
        is_ris_dest = any(point['x'] == ris['x'] and point['y'] == ris['y'] for ris in ris_points)
        dim_dest = globals['N'] if is_ris_dest else globals['K']

        distance = calculate_distance(transmitter, point)
        dim_source = globals['K']
        if line_intersects_building(buildings, transmitter, point) or distance == np.inf:
            channel = np.zeros((dim_dest, dim_source))
        else:
            channel = calculate_mimo_channel_gain(distance, dim_source, dim_dest)
        channels.append((transmitter, point, channel))
    
        for source_point in ris_points:
            distance = calculate_distance(source_point, point)
            dim_source = globals['N']

            if line_intersects_building(buildings, source_point, point) or distance == np.inf:
                channel = np.zeros((dim_dest, dim_source))
            else:
                channel = calculate_mimo_channel_gain(distance, dim_source, dim_dest)
            channels.append((source_point, point, channel))
        return channels

    n_processes = min(cpu_count(), max_cpu_count)
    print(f"Generating random channels from {len(ris_points)+1} sources to {len(points)} grid points using {n_processes} CPUs...")
    with Pool(processes=n_processes) as pool:
        results: List[List[Tuple[Point, Point, ndarray]]] = list(tqdm(
            pool.imap(compute_grid_channels, points),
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
            P, _ = calculate_ris_reflection_matrice(K, N, len(connected_Gs), connected_Gs, H, eta)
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
        P, _ = calculate_ris_reflection_matrice(K, N, len(connected_Gs), modified_Gs, H, eta)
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
        self.ris_orientations: Dict[str, float | None] = {
            f'P{i+1}': (float(np.radians(manual_yaws[i])) if manual_yaws is not None else None)
            for i in range(len(situation['ris_points']))
        }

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

        # todo remove
        # self.log_graphs()   
       
        self.stat_grids = {
            'BER path loss product': Grid(self.grid_width, self.grid_height),
            'BER path loss active': Grid(self.grid_width, self.grid_height),
            'SNR path loss product': Grid(self.grid_width, self.grid_height),
            'SNR path loss active': Grid(self.grid_width, self.grid_height),
            # todo snr from T and RISs
            # 'SNR from T': Grid(self.grid_width, self.grid_height),
        }
        # todo snr from T and RISs
        # for i in range(self.M):
        #     self.stat_grids[f'SNR from P{i+1}'] = Grid(self.grid_width, self.grid_height)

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
    
    def get_new_RIS_configurations(self):
        Ps: Dict[str, ndarray] = {}
        chain_to_last_P: Dict[str, ndarray] = {}
        normalitation_factor_for_chain_to_last_P: Dict[str, float] = {}
        chain_atten: Dict[str, float] = {}

        def get_normalize_factor(H: ndarray):
            return 1 / np.max(np.abs(H))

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

            if self.parent_tree[p_label] == 'T':
                H = self.channel_graph['T'][p_label]
                P, _ = calculate_ris_reflection_matrice(globals['K'], globals['N'], len(connected_receivers), connected_receivers_channel_gain, H, globals['eta'])
                Ps[p_label] = P
                chain_to_last_P[p_label] = P @ H
                normalitation_factor_for_chain_to_last_P[p_label] = get_normalize_factor(H)
                yaw_p = self.ris_orientations.get(p_label)
                chain_atten[p_label] = (
                    ris_leg_atten(self.points[p_label], self.points['T'], yaw_p)
                    if yaw_p is not None else 1.0
                )
            else:
                P_chain: List[ndarray] = []
                C_chain: List[ndarray] = []
                atten_acc = 1.0
                prev_label = p_label
                curr_label = self.parent_tree[p_label]
                while curr_label != 'T':
                    if curr_label[0] != 'P':
                        curr_label = self.parent_tree[curr_label]
                        continue
                    calculate_P(curr_label)
                    P = Ps[curr_label]
                    C = self.channel_graph[prev_label][curr_label]
                    yaw_prev = self.ris_orientations.get(prev_label)
                    yaw_curr = self.ris_orientations.get(curr_label)
                    if yaw_prev is not None:
                        atten_acc *= ris_leg_atten(self.points[prev_label], self.points[curr_label], yaw_prev)
                    if yaw_curr is not None:
                        atten_acc *= ris_leg_atten(self.points[curr_label], self.points[prev_label], yaw_curr)
                    P_chain.insert(0, P)
                    C_chain.insert(0, C)
                    prev_label = curr_label
                    curr_label = self.parent_tree[curr_label]
                H = self.channel_graph['T'][prev_label]
                yaw_root = self.ris_orientations.get(prev_label)
                if yaw_root is not None:
                    atten_acc *= ris_leg_atten(self.points[prev_label], self.points['T'], yaw_root)
                P_prev = unify_ris_reflection_matrices(P_chain, C_chain)
                modified_Gs = [G @ P_prev @ C_chain[-1] for G in connected_receivers_channel_gain]
                P, _ = calculate_ris_reflection_matrice(globals['K'], globals['N'], len(connected_receivers), modified_Gs, H, globals['eta'])
                Ps[p_label] = P
                chain_to_last_P[p_label] = P_prev @ C_chain[-1] @ P @ H
                normalitation_factor_for_chain_to_last_P[p_label] = get_normalize_factor(H)
                for C in C_chain:
                    normalitation_factor_for_chain_to_last_P[p_label] *= get_normalize_factor(C)
                chain_atten[p_label] = atten_acc

        for p_label, p_point in self.points.items():
            calculate_P(p_label)

        return Ps, chain_to_last_P, normalitation_factor_for_chain_to_last_P, chain_atten

    def _actor_yaw(self, label: str) -> float | None:
        """Yaw (radians) for a named actor (T, P*, R*) for arrow rendering."""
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
        ax.yaxis.set_major_locator(plt.MultipleLocator(5))
        ax.xaxis.set_major_locator(plt.MultipleLocator(5))
        # Remove duplicate zero label from Y axis
        yticks = ax.get_yticks()
        ax.set_yticklabels(['' if t == 0 else f'{int(t)}' for t in yticks])

        try:
            plt.savefig(f"{results_folder_pdf}/{title}.pdf", dpi=300, format='pdf', bbox_inches='tight')
            print(f"Saved {title}.pdf")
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

def process_point(ber_heatmap: HeatmapGenerator, point_grid: Point) -> Tuple[
    Dict[PathLoss, float],
    Dict[str, float],
    str | None
]:
    is_building = np.isnan(ber_heatmap.grid[point_grid])
    if is_building: return empty_ber, empty_snr, None
    if not can_point_receive_signal(ber_heatmap, point_grid): return empty_ber, empty_snr, None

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
        return empty_ber, empty_snr, point_label

    # ! mean_power is used only to set the BER as np.nan
    # ! power_from_Ps is not useful

    B = channel_gain_from.get('T', np.zeros((globals['K'], globals['K']), dtype=complex))

    # Skip if this point is a RIS position
    if point_label is not None and point_label[0] == 'P':
        return empty_ber, empty_snr, point_label

    num_symbols = globals['num_symbols']
    has_direct_path = distance_from['T'] != np.inf

    # Collect all reachable RIS directly connected to T
    reachable_ris: List[str] = []
    for p_label in ber_heatmap.points.keys():
        if p_label[0] != 'P':
            continue
        if distance_from.get(p_label, np.inf) == np.inf:
            continue
        if p_label not in channel_gain_from:
            continue
        if ber_heatmap.parent_tree.get(p_label) == 'T':
            reachable_ris.append(p_label)

    # Check for multi-RIS chains (parent != T) - use fallback loop
    has_multi_ris_chain = any(
        p_label[0] == 'P' and
        distance_from.get(p_label, np.inf) != np.inf and
        ber_heatmap.parent_tree.get(p_label) != 'T'
        for p_label in ber_heatmap.points.keys()
    )

    if not reachable_ris and not has_multi_ris_chain:
        # NO RIS PATH: Vectorized batch simulation with direct channel only
        # Skip if B has wrong shape (e.g., grid point coincides with RIS position in channel matrix)
        if B.shape != (globals['K'], globals['K']):
            return empty_ber, empty_snr, point_label

        if globals['use_noise_floor']:
            noise_batch = create_batch_noise_from_noise_floor(globals['K'], num_symbols)
        else:
            power_from_T = calculate_channel_power(B)
            noise_batch = create_batch_noise_from_snr(globals['K'], num_symbols, globals['snr_db'], power_from_T)

        effective_zero = np.zeros((globals['K'], globals['K']), dtype=complex)
        if has_direct_path:
            ber_val = simulate_ssk_batch_direct(globals['K'], B, effective_zero, noise_batch, globals['Pt_dbm'])
        else:
            ber_val = simulate_ssk_batch_reflection(globals['K'], effective_zero, noise_batch, globals['Pt_dbm'])

        signal_power = calculate_signal_power_from_channel_using_ssk(globals['K'], B, globals['Pt_dbm'])
        noise_power = calculate_signal_power(noise_batch[0])
        snr_val = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else 0.0

        ber: Dict[PathLoss, float] = {'product': ber_val, 'active': ber_val}
        snr: Dict[str, float] = {'product': snr_val, 'active': snr_val, 'T': snr_val}
        return ber, snr, point_label

    if reachable_ris and not has_multi_ris_chain:
        # VECTORIZED RIS PATH: All RIS directly connected to T
        # Precompute null spaces and generate batch p vectors for each RIS
        ris_data: List[Tuple[ndarray, ndarray, ndarray, float]] = []  # (F, H, p_batch, norm_factor)

        for p_label in reachable_ris:
            F = channel_gain_from[p_label]  # RIS to point (K, N)
            H = ber_heatmap.channel_graph['T'][p_label]  # T to RIS (N, K)

            yaw_p = ber_heatmap.ris_orientations.get(p_label)
            if yaw_p is not None:
                p_point = ber_heatmap.points[p_label]
                att_in = ris_leg_atten(p_point, ber_heatmap.points['T'], yaw_p)
                att_out = ris_leg_atten(p_point, point, yaw_p)
                H = att_in * H
                F = att_out * F

            norm_factor = 1.0 / np.max(np.abs(H))  # Active path normalization

            # Get connected receivers for null space
            connected_Gs: List[ndarray] = []
            for r_label in ber_heatmap.points.keys():
                if r_label[0] != 'R':
                    continue
                if ber_heatmap.distance_graph[p_label][r_label] == np.inf:
                    continue
                connected_Gs.append(ber_heatmap.channel_graph[p_label][r_label])

            null_space_basis = compute_null_space_basis(
                globals['K'], globals['N'], len(connected_Gs), connected_Gs, H
            )
            p_batch = batch_generate_p_vectors(null_space_basis, num_symbols, globals['eta'])
            ris_data.append((F, H, p_batch, norm_factor))

        # Compute combined effective channel batch from all RIS (product and active)
        effective_batch_product = np.zeros((num_symbols, globals['K'], globals['K']), dtype=complex)
        effective_batch_active = np.zeros((num_symbols, globals['K'], globals['K']), dtype=complex)
        for F, H, p_batch, norm_factor in ris_data:
            # F @ diag(p) @ H for each symbol
            PH_batch = p_batch[:, :, None] * H[None, :, :]  # (num_symbols, N, K)
            contrib = np.einsum('kn,snj->skj', F, PH_batch)
            effective_batch_product += contrib
            effective_batch_active += contrib * norm_factor

        # Generate noise batch
        if globals['use_noise_floor']:
            noise_batch = create_batch_noise_from_noise_floor(globals['K'], num_symbols)
        else:
            power_ref = calculate_channel_power(B) if has_direct_path else calculate_channel_power(effective_batch_product[0])
            noise_batch = create_batch_noise_from_snr(globals['K'], num_symbols, globals['snr_db'], power_ref)

        # Batch SSK simulation with per-symbol effective channels
        n_bits = int(np.log2(globals['K']))
        Pt_mw = 10 ** (globals['Pt_dbm'] / 10)
        sqrt_Pt = np.sqrt(Pt_mw)

        true_indices = np.random.randint(0, globals['K'], num_symbols)

        def compute_ber_for_batch(effective_batch: ndarray) -> float:
            if has_direct_path:
                total_batch = B[None, :, :] + effective_batch
            else:
                total_batch = effective_batch

            y_signals = sqrt_Pt * total_batch[np.arange(num_symbols), :, true_indices]
            y_all = y_signals + noise_batch

            if has_direct_path:
                references = sqrt_Pt * B
                diff = y_all[:, None, :] - references.T[None, :, :]
                distances = np.sum(np.abs(diff) ** 2, axis=2)
                detected_indices = np.argmin(distances, axis=1)
            else:
                energies = np.abs(y_all) ** 2
                detected_indices = np.argmax(energies, axis=1)

            bit_errors = np.bitwise_xor(true_indices, detected_indices)
            error_counts = np.array([bin(x).count('1') for x in bit_errors])
            return np.sum(error_counts) / (num_symbols * n_bits)

        ber_product = compute_ber_for_batch(effective_batch_product)
        ber_active = compute_ber_for_batch(effective_batch_active)

        noise_power = calculate_signal_power(noise_batch[0])
        signal_power_product = calculate_signal_power_from_channel_using_ssk(globals['K'], B + effective_batch_product[0], globals['Pt_dbm'])
        signal_power_active = calculate_signal_power_from_channel_using_ssk(globals['K'], B + effective_batch_active[0], globals['Pt_dbm'])
        snr_product = 10 * np.log10(signal_power_product / noise_power) if noise_power > 0 else 0.0
        snr_active = 10 * np.log10(signal_power_active / noise_power) if noise_power > 0 else 0.0

        ber: Dict[PathLoss, float] = {'product': ber_product, 'active': ber_active}
        snr: Dict[str, float] = {'product': snr_product, 'active': snr_active, 'T': snr_product}
        return ber, snr, point_label

    # FALLBACK: Multi-RIS chains - use original loop
    errors: Dict[PathLoss, int] = {'product': 0, 'active': 0}
    snr_accum: Dict[PathLoss, float] = {'product': 0.0, 'active': 0.0}
    snr_T_accum = 0.0

    for n in range(num_symbols):
        Ps, chain_to_last_P, norm_factors, chain_atten = ber_heatmap.get_new_RIS_configurations()
        effective_channel: Dict[PathLoss, ndarray] = {
            'product': np.zeros((globals['K'], globals['K']), dtype=complex),
            'active': np.zeros((globals['K'], globals['K']), dtype=complex)
        }

        for p_label in ber_heatmap.points.keys():
            if p_label[0] != 'P' or distance_from.get(p_label, np.inf) == np.inf:
                continue
            if p_label not in channel_gain_from:
                continue
            F = channel_gain_from[p_label]
            PH = chain_to_last_P[p_label]
            yaw_p = ber_heatmap.ris_orientations.get(p_label)
            leaf_atten = (
                ris_leg_atten(ber_heatmap.points[p_label], point, yaw_p)
                if yaw_p is not None else 1.0
            )
            total_atten = chain_atten[p_label] * leaf_atten
            effective_channel['product'] += total_atten * (F @ PH)
            effective_channel['active'] += total_atten * (F @ (PH * norm_factors[p_label]))

        if globals['use_noise_floor']:
            noise = create_random_noise_vector_from_noise_floor(globals['K'])
        else:
            power_ref = calculate_channel_power(B) if has_direct_path else calculate_channel_power(effective_channel['product'])
            noise = create_random_noise_vector_from_snr(globals['K'], globals['snr_db'], power_ref)

        for path_loss in path_loss_types:
            if has_direct_path:
                errors[path_loss] += simulate_ssk_transmission_direct(globals['K'], B, effective_channel[path_loss], noise, globals['Pt_dbm'])
            else:
                errors[path_loss] += simulate_ssk_transmission_reflection(globals['K'], effective_channel[path_loss], noise, globals['Pt_dbm'])

        noise_power = calculate_signal_power(noise)
        if noise_power > 0:
            for path_loss in path_loss_types:
                total_channel = (B + effective_channel[path_loss]) if has_direct_path else effective_channel[path_loss]
                signal_power = calculate_signal_power_from_channel_using_ssk(globals['K'], total_channel, globals['Pt_dbm'])
                if signal_power > 0:
                    snr_accum[path_loss] += 10 * np.log10(signal_power / noise_power)
            if has_direct_path:
                power_T = calculate_signal_power_from_channel_using_ssk(globals['K'], B, globals['Pt_dbm'])
                if power_T > 0:
                    snr_T_accum += 10 * np.log10(power_T / noise_power)

    ber = {pl: errors[pl] / num_symbols for pl in path_loss_types}
    snr: Dict[str, float] = {
        'product': snr_accum['product'] / num_symbols,
        'active': snr_accum['active'] / num_symbols,
        'T': snr_T_accum / num_symbols,
    }
    return ber, snr, point_label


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
    power_sources = ['T'] + [f'P{i+1}' for i in range(len(ris_points))]
    for src in power_sources:
        render_power_heatmap(
            channel_matrix, situation, source=src,
            save_path=f"{results_folder_pdf}/{title} - Power from {src}.pdf",
            title=(fr"$|H|$ from {src}" if src == 'T'
                   else fr"$|G \cdot I|$ from {src} (no diagonalization, $P = I$)"),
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
            title=fr"$|G \cdot P|$ from {p_label} (post-diagonalization)",
        )

    if not data_already_present:
        ber_heatmap = HeatmapGenerator(situation, channel_matrix)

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

        def multithread_fn(point: Point):
            res = process_point(ber_heatmap, point)
            if res == None: return None
            ber, snr, point_label = res
            return point, ber, snr, point_label

        if parallel_processing:
            n_processes = min(cpu_count(), max_cpu_count)
            chunksize = 200
            print(f"Using {n_processes} CPU cores (chunksize={chunksize}).")
            with Pool(processes=n_processes) as pool:
                results = list(tqdm(
                    pool.imap(multithread_fn, points_list, chunksize=chunksize),
                    total=len(points_list),
                    desc="Processing grid points"
                ))
        else:
            print("Parallel processing is disabled. Processing grid points sequentially.")
            results = []
            for point in tqdm(points_list, desc="Processing grid points"):
                results.append(multithread_fn(point))

        for res in results:
            if res == None: continue
            point, ber, snr, point_label = res
            ber_heatmap.stat_grids['BER path loss product'][point] = ber['product']
            ber_heatmap.stat_grids['BER path loss active'][point] = ber['active']

            ber_heatmap.stat_grids['SNR path loss product'][point] = snr['product']
            ber_heatmap.stat_grids['SNR path loss active'][point] = snr['active']

        np.savez(
            data_filename,
            globals=np.array([globals], dtype=object),
            ber_heatmap=np.array([ber_heatmap], dtype=object)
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


    ber_heatmap.visualize(title=f"{title} - BER path loss product", grid=ber_heatmap.stat_grids['BER path loss product'], vmin=0.0, vmax=0.5, label='BER', show_receivers_values=True, show_legend=False)
    ber_heatmap.visualize(title=f"{title} - BER path loss active", grid=ber_heatmap.stat_grids['BER path loss active'], vmin=0.0, vmax=0.5, label='BER', show_receivers_values=True, show_legend=False)

    ber_heatmap.visualize(title=f"{title} - SNR path loss product", grid=ber_heatmap.stat_grids['SNR path loss product'], label='SNR', show_receivers_values=True, show_legend=False, vmin=-200.0, vmax=100.0)
    ber_heatmap.visualize(title=f"{title} - SNR path loss active", grid=ber_heatmap.stat_grids['SNR path loss active'], label='SNR', show_receivers_values=True, show_legend=False, vmin=-200.0, vmax=100.0)
    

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

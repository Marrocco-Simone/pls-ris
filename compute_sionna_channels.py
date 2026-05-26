import argparse
import os

def _parse_gpu_flag() -> bool:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gpu', action='store_true')
    args, _ = parser.parse_known_args()
    return args.gpu

_USE_GPU = _parse_gpu_flag()

import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, Camera, PathSolver, mi # pyright: ignore[reportMissingImports]
import time
import gc
import drjit as dr # pyright: ignore[reportMissingImports]
from typing import Tuple, Dict, List, TypedDict, Optional
from tqdm import tqdm
from heatmap_situations import situations, Situation, Point, Building, ChannelMatrix
from heatmap_utils import line_intersects_building, is_point_inside_building
from multiprocess import Pool, cpu_count # pyright: ignore[reportAttributeAccessIssue]
from sionna_utils import Actor, create_tx_actor, create_ris_actor, create_rx_actor, calculate_orientation, resolve_ris_yaw

if _USE_GPU:
    try:
        dr.set_backend('cuda')
        print("Dr.Jit backend set to CUDA")
    except Exception as e:
        print(f"Could not set Dr.Jit backend to CUDA ({e}); falling back to CPU")
        dr.set_backend('cpu')
else:
    try:
        dr.set_backend('cpu')
        print("Dr.Jit backend set to CPU")
    except Exception:
        print("Could not set Dr.Jit backend to CPU, continuing...")
    print("CPU mode enabled (use --gpu for GPU acceleration)")


dr.set_expand_threshold(1024 * 1024 * 1024)


class SionnaGlobals(TypedDict):
    K: int
    N: int
    max_depth: int
    los: bool
    specular_reflection: bool
    diffuse_reflection: bool
    refraction: bool
    seed: int
    samples_per_src: int
    max_num_paths_per_src: int


sionna_globals: SionnaGlobals = {
    'K': 4,
    'N': 36,
    'max_depth': 10,
    'los': True,
    'specular_reflection': True,
    'diffuse_reflection': False,
    'refraction': True,
    'seed': 42,
    'samples_per_src': 100_000,
    'max_num_paths_per_src': 100_000,
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments to override sionna_globals."""
    parser = argparse.ArgumentParser(
        description='Compute Sionna ray-traced channel matrices'
    )
    
    parser.add_argument('--K', type=int, help='Number of transmit antennas')
    parser.add_argument('--N', type=int, help='Number of RIS elements')
    parser.add_argument('--max_depth', type=int, help='Maximum depth for path tracing')
    parser.add_argument('--los', dest='los', action='store_true', help='Enable line-of-sight')
    parser.add_argument('--no_los', dest='los', action='store_false', help='Disable line-of-sight')
    parser.set_defaults(los=None)
    parser.add_argument('--specular_reflection', dest='specular_reflection', action='store_true',
                        help='Enable specular reflection')
    parser.add_argument('--no_specular_reflection', dest='specular_reflection', action='store_false',
                        help='Disable specular reflection')
    parser.set_defaults(specular_reflection=None)
    parser.add_argument('--diffuse_reflection', dest='diffuse_reflection', action='store_true',
                        help='Enable diffuse reflection')
    parser.add_argument('--no_diffuse_reflection', dest='diffuse_reflection', action='store_false',
                        help='Disable diffuse reflection')
    parser.set_defaults(diffuse_reflection=None)
    parser.add_argument('--refraction', dest='refraction', action='store_true', help='Enable refraction')
    parser.add_argument('--no_refraction', dest='refraction', action='store_false', help='Disable refraction')
    parser.set_defaults(refraction=None)
    parser.add_argument('--seed', type=int, help='Random seed for path solver')
    parser.add_argument('--samples_per_src', type=int,
                        help='Path solver Monte-Carlo samples per source (default 100k; lower if OOM)')
    parser.add_argument('--max_num_paths_per_src', type=int,
                        help='Path solver buffer capacity per source — dominant VRAM lever '
                             '(default 100k; Sionna default is 1M; lower if OOM)')
    parser.add_argument('--gpu', action='store_true', help='Enable GPU acceleration (default: CPU)')
    parser.add_argument('--subsquare', type=str, default=None,
                        help='Limit computation to subsquare: x,y,width,height in real coordinates (e.g., 4,4,8,8)')

    return parser.parse_args()


Subsquare = Tuple[float, float, float, float]


def parse_subsquare(subsquare_str: Optional[str]) -> Optional[Subsquare]:
    if subsquare_str is None:
        return None
    parts = subsquare_str.split(',')
    if len(parts) != 4:
        raise ValueError("subsquare must be x,y,width,height (e.g., 4,4,8,8)")
    x, y, width, height = (float(p) for p in parts)
    return (x, y, width, height)


def is_point_in_subsquare(point: Point, subsquare: Optional[Subsquare]) -> bool:
    if subsquare is None:
        return True
    x, y, width, height = subsquare
    return x <= point['x'] < x + width and y <= point['y'] < y + height


def update_globals_from_args(args: argparse.Namespace) -> None:
    """Override sionna_globals values with command-line arguments."""
    global sionna_globals
    
    if args.K is not None:
        sionna_globals['K'] = args.K
    if args.N is not None:
        sionna_globals['N'] = args.N
    if args.max_depth is not None:
        sionna_globals['max_depth'] = args.max_depth
    if args.los is not None:
        sionna_globals['los'] = args.los
    if args.specular_reflection is not None:
        sionna_globals['specular_reflection'] = args.specular_reflection
    if args.diffuse_reflection is not None:
        sionna_globals['diffuse_reflection'] = args.diffuse_reflection
    if args.refraction is not None:
        sionna_globals['refraction'] = args.refraction
    if args.seed is not None:
        sionna_globals['seed'] = args.seed
    if args.samples_per_src is not None:
        sionna_globals['samples_per_src'] = args.samples_per_src
    if args.max_num_paths_per_src is not None:
        sionna_globals['max_num_paths_per_src'] = args.max_num_paths_per_src


MAX_TX_ANT_PER_CALL = 144
MAX_RX_ANT_PER_CALL = 144
SCENE_FREQUENCY_HZ = 3.5e9
SPEED_OF_LIGHT = 299792458.0


def _is_oom_exception(exc: BaseException) -> bool:
    """Walk the __cause__/__context__ chain. Dr.Jit wraps OOMs in a generic
    dr.while_loop() RuntimeError, so the underlying jit_malloc message lives
    in the cause, not in str(exc) of the top-level exception."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        msg = str(exc)
        if "jit_malloc" in msg or "out of memory" in msg.lower():
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _make_array_chunks(actor: Actor, max_per_call: int, lam: float):
    """Split an actor's PlanarArray into sub-arrays of at most `max_per_call`
    elements. Each sub-array is positioned at the centroid of the elements it
    represents (offset from the actor's center along the array's local axis).

    Local frame of a PlanarArray (Sionna RT): num_rows runs along local +z,
    num_cols runs along local +y, normal is local +x. With yaw-only orientation
    (pitch=roll=0 for our actors per sionna_utils), world axes are:
      local +z → (0, 0, 1)
      local +y → (-sin yaw, cos yaw, 0)

    Splits along the longer axis. Returns a list of
    (num_rows, num_cols, position_world) tuples.
    """
    n_total = actor.rows * actor.cols
    if n_total <= max_per_call:
        return [(actor.rows, actor.cols, list(actor.position))]

    yaw = actor.orientation[0]
    pos = np.array(actor.position, dtype=float)

    if actor.rows >= actor.cols:
        per_chunk_rows = max(1, max_per_call // actor.cols)
        axis = np.array([0.0, 0.0, 1.0])
        size = actor.rows
        fixed_dim = actor.cols
        split_along_rows = True
    else:
        per_chunk_cols = max(1, max_per_call // actor.rows)
        axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        size = actor.cols
        fixed_dim = actor.rows
        split_along_rows = False
        per_chunk_rows = per_chunk_cols  # alias for the loop below

    chunks = []
    for s in range(0, size, per_chunk_rows):
        e = min(s + per_chunk_rows, size) - 1
        chunk_len = e - s + 1
        centroid_offset = ((s + e) / 2.0 - (size - 1) / 2.0) * 0.5 * lam
        sub_pos = pos + centroid_offset * axis
        if split_along_rows:
            chunks.append((chunk_len, fixed_dim, sub_pos.tolist()))
        else:
            chunks.append((fixed_dim, chunk_len, sub_pos.tolist()))
    return chunks


def _run_path_solver_chunk(scene, p_solver: PathSolver, rx_name: str,
                           num_rows: int, num_cols: int,
                           rx_position, rx_orient) -> np.ndarray:
    """Set the scene rx_array, add a Receiver, run the solver, return h_chunk
    of shape (num_rows*num_cols, tx_ant), and clean up the receiver."""
    scene.rx_array = PlanarArray(
        num_rows=num_rows,
        num_cols=num_cols,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )
    rx_obj = Receiver(rx_name,
                      position=mi.Point3f([float(p) for p in rx_position]),
                      orientation=mi.Point3f(rx_orient))
    scene.add(rx_obj)

    paths = p_solver(
        scene=scene,
        max_depth=sionna_globals['max_depth'],
        los=sionna_globals['los'],
        specular_reflection=sionna_globals['specular_reflection'],
        diffuse_reflection=sionna_globals['diffuse_reflection'],
        refraction=sionna_globals['refraction'],
        synthetic_array=False,
        seed=sionna_globals['seed'],
        samples_per_src=sionna_globals['samples_per_src'],
        max_num_paths_per_src=sionna_globals['max_num_paths_per_src'],
    )

    a, tau = paths.cir(normalize_delays=True, out_type="numpy")
    h = np.sum(a, axis=-2)
    h_chunk = np.squeeze(h)
    if h_chunk.ndim == 1:
        # squeeze collapsed rx_ant=1; restore (1, tx_ant)
        h_chunk = h_chunk[np.newaxis, :]
    elif h_chunk.ndim > 2:
        h_chunk = h_chunk.reshape(h_chunk.shape[-2], h_chunk.shape[-1])

    scene.remove(rx_name)
    del paths, a, tau, h, rx_obj
    return h_chunk


def compute_channel_matrix(scene, my_cam, tx: Actor, rx: Actor, p_solver: PathSolver) -> np.ndarray:
    """Compute channel matrix between transmitter and receiver.

    The path solver allocates buffers proportional to tx_ant × rx_ant ×
    samples_per_src. For large arrays (24×24 RIS = 576 antennas) this blows
    past 16 GB VRAM regardless of which side is large. We split both tx and
    rx arrays into sub-arrays of at most MAX_*_ANT_PER_CALL elements,
    position each sub-array at the centroid of its elements, run the solver
    for each (tx_chunk, rx_chunk) pair, and assemble the full channel matrix.
    """
    lam = SPEED_OF_LIGHT / SCENE_FREQUENCY_HZ
    tx_chunks = _make_array_chunks(tx, MAX_TX_ANT_PER_CALL, lam)
    rx_chunks = _make_array_chunks(rx, MAX_RX_ANT_PER_CALL, lam)

    tx_orient = [float(x) for x in tx.orientation]
    rx_orient = [float(x) for x in rx.orientation]

    cols_blocks: List[np.ndarray] = []
    for tx_rows, tx_cols, tx_position in tx_chunks:
        scene.tx_array = PlanarArray(
            num_rows=tx_rows,
            num_cols=tx_cols,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V"
        )
        tx_obj = Transmitter(tx.name,
                             position=mi.Point3f([float(p) for p in tx_position]),
                             orientation=mi.Point3f(tx_orient))
        scene.add(tx_obj)

        rows_blocks: List[np.ndarray] = []
        for rx_rows, rx_cols, rx_position in rx_chunks:
            h_chunk = _run_path_solver_chunk(scene, p_solver, rx.name,
                                             rx_rows, rx_cols, rx_position,
                                             rx_orient)
            rows_blocks.append(h_chunk)
        h_for_tx_chunk = np.concatenate(rows_blocks, axis=0)
        cols_blocks.append(h_for_tx_chunk)

        scene.remove(tx.name)
        del tx_obj

    h_numpy = np.concatenate(cols_blocks, axis=1)

    if h_numpy.ndim > 2:
        print(f"Warning: Expected channel matrix to be 2D, but got shape {h_numpy.shape}. Attempting to reshape.")
        h_numpy = h_numpy.reshape(h_numpy.shape[-2], h_numpy.shape[-1])

    return h_numpy

def get_checkpoint_path(situation: Situation, output_dir: str) -> str:
    """Get the checkpoint file path for a scenario."""
    simulation_name = situation['simulation_name']
    return os.path.join(
        output_dir,
        f"checkpoint_{simulation_name}_K{sionna_globals['K']}_N{sionna_globals['N']}.npz"
    )


def save_checkpoint(channel_matrix: ChannelMatrix, processed_indices: set, checkpoint_path: str):
    """Save checkpoint with current progress."""
    np.savez(
        checkpoint_path,
        channel_matrix=np.array([channel_matrix], dtype=object),
        processed_indices=np.array(list(processed_indices))
    )
    # print(f"\n✓ Checkpoint saved: {len(processed_indices)} grid points processed")


def load_checkpoint(checkpoint_path: str) -> Tuple[ChannelMatrix | None, set]:
    """Load checkpoint if it exists."""
    if not os.path.exists(checkpoint_path):
        return None, set()

    try:
        data = np.load(checkpoint_path, allow_pickle=True)
        channel_matrix = data['channel_matrix'][0]
        processed_indices = set(data['processed_indices'].tolist())
        print(f"✓ Loaded checkpoint: {len(processed_indices)} grid points already processed")
        return channel_matrix, processed_indices
    except Exception as e:
        print(f"Warning: Could not load checkpoint: {e}")
        return None, set()


CHECKPOINT_INTERVAL = 500  # Save every N grid points


def compute_channels_for_scenario(situation: Situation, output_dir: str, subsquare: Optional[Subsquare] = None) -> ChannelMatrix | None:
    """Compute all channel matrices for a single scenario."""
    global sionna_globals
    K = sionna_globals['K']
    N = sionna_globals['N']

    simulation_name = situation['simulation_name']
    print(f"\n{'='*60}")
    print(f"Processing scenario: {simulation_name}")
    print(f"{'='*60}")

    scene_path = f"mesh_scene/{simulation_name}.xml"
    if not os.path.exists(scene_path):
        print(f"Error: Scene file not found: {scene_path}")
        return None

    # Check for existing checkpoint
    checkpoint_path = get_checkpoint_path(situation, output_dir)
    channel_matrix, processed_indices = load_checkpoint(checkpoint_path)

    print(f"Loading scene: {scene_path}")
    scene = load_scene(scene_path)
    scene.frequency = SCENE_FREQUENCY_HZ
    my_cam = Camera(position=mi.Point3f([situation['width']/2, situation['height']/2, 30]),
                   look_at=[situation['width']/2, situation['height']/2, 0])
    p_solver = PathSolver()

    grid_width = int(situation['width'] / situation['resolution'])
    grid_height = int(situation['height'] / situation['resolution'])

    if channel_matrix is None:
        channel_matrix = ChannelMatrix()
        channel_matrix.situation_name = simulation_name
        channel_matrix.metadata = {
            'K': K,
            'N': N,
            'max_depth': sionna_globals['max_depth'],
            'los': sionna_globals['los'],
            'specular_reflection': sionna_globals['specular_reflection'],
            'diffuse_reflection': sionna_globals['diffuse_reflection'],
            'refraction': sionna_globals['refraction'],
            'seed': sionna_globals['seed'],
            'width': situation['width'],
            'height': situation['height'],
            'resolution': situation['resolution'],
            'grid_width': grid_width,
            'grid_height': grid_height
        }
    else:
        # Ensure metadata is up to date
        channel_matrix.metadata['grid_width'] = grid_width
        channel_matrix.metadata['grid_height'] = grid_height

    transmitter = situation['transmitter']
    ris_points = situation['ris_points']
    receivers = situation['receivers']
    buildings = situation['buildings']

    M = len(ris_points)
    J = len(receivers)

    print(f"Scenario parameters:")
    print(f"  Grid: {grid_width} × {grid_height} = {grid_width * grid_height} points")
    print(f"  Transmitter: {transmitter}")
    print(f"  RIS points: {M}")
    print(f"  Receivers: {J}")
    print(f"  Buildings: {len(buildings)}")

    print(f"\n{'='*60}")
    print("Computing point-to-point channels...")
    print(f"{'='*60}")

    actor_T = create_tx_actor(transmitter, ris_points, receivers, K, buildings)

    actors_P = []
    for i, ris_point in enumerate(ris_points):
        yaw_rad = resolve_ris_yaw(situation, i, ris_point, transmitter, receivers)
        actors_P.append(create_ris_actor(f'P{i+1}', ris_point, yaw_rad, N))

    actors_R = []
    for i, receiver in enumerate(receivers):
        actors_R.append(create_rx_actor(f'R{i+1}', receiver, ris_points, transmitter, K, buildings))

    print(f"\n{'='*60}")
    print("Computing channels from sources to all grid points...")
    print(f"{'='*60}")

    grid_points = []
    # First, add RIS and receiver points as destinations
    for ris_point in ris_points:
        grid_points.append((int(ris_point['x'] / situation['resolution']), 
                          int(ris_point['y'] / situation['resolution']), 
                          ris_point))
    for receiver in receivers:
        grid_points.append((int(receiver['x'] / situation['resolution']), 
                          int(receiver['y'] / situation['resolution']), 
                          receiver))
    
    # Then add all grid points (special points always included, regardless of subsquare)
    special_coords = {(p['x'], p['y']) for p in ris_points + receivers}
    skipped_inside_building = 0
    skipped_outside_subsquare = 0
    for y in range(grid_height):
        for x in range(grid_width):
            point: Point = {
                'x': x * situation['resolution'],
                'y': y * situation['resolution']
            }
            if is_point_inside_building(point, buildings):
                skipped_inside_building += 1
                continue
            if (point['x'], point['y']) in special_coords:
                continue
            if not is_point_in_subsquare(point, subsquare):
                skipped_outside_subsquare += 1
                continue
            grid_points.append((x, y, point))

    source_actors: List[Actor] = [actor_T] + actors_P
    source_points: List[Point] = [transmitter] + ris_points

    remaining_points = len(grid_points) - len(processed_indices)
    print(f"Processing {len(source_actors)} sources × {len(grid_points)} grid points = {len(source_actors) * len(grid_points)} channels")
    print(f"(Skipped {skipped_inside_building} points inside buildings)")
    if subsquare is not None:
        print(f"(Skipped {skipped_outside_subsquare} points outside subsquare {subsquare})")
    if processed_indices:
        print(f"(Resuming: {len(processed_indices)} already processed, {remaining_points} remaining)")
    print(f"Sources: {[sa.name for sa in source_actors]}")

    # Initialize logging structures
    channel_stats = {
        'total_attempted': 0,
        'total_succeeded': 0,
        'total_failed': 0,
        'total_blocked': 0,
        'by_source': {},
        'channel_powers': [],
        'error_types': {},
        'errors_logged': 0
    }
    MAX_DETAILED_ERRORS = 10

    for source_actor, source_point in zip(source_actors, source_points):
        source_name = source_actor.name
        channel_stats['by_source'][source_name] = {
            'attempted': 0,
            'succeeded': 0,
            'failed': 0,
            'blocked': 0,
            'powers': [],
            'error_types': {}
        }

    points_since_checkpoint = 0

    for grid_idx, (grid_x, grid_y, point) in enumerate(tqdm(grid_points, desc="Grid points")):
        # Skip already processed points
        if grid_idx in processed_indices:
            continue

        is_ris_dest = point in ris_points
        dim_dest = N if is_ris_dest else K

        # Orient grid point toward transmitter (not fixed orientation)
        grid_orientation = calculate_orientation(point, transmitter)

        grid_actor = Actor(
            f'Grid_{grid_x}_{grid_y}',
            (point['x'], point['y'], 1.5),
            grid_orientation,
            rows=1,
            cols=dim_dest
        )

        for source_actor, source_point in zip(source_actors, source_points):
            source_name = source_actor.name
            if source_point['x'] == point['x'] and source_point['y'] == point['y']:
                continue
            channel_stats['total_attempted'] += 1
            channel_stats['by_source'][source_name]['attempted'] += 1

            if line_intersects_building(buildings, source_point, point):
                channel_stats['total_blocked'] += 1
                channel_stats['by_source'][source_name]['blocked'] += 1
                continue

            try:
                channel = compute_channel_matrix(scene, my_cam, source_actor, grid_actor, p_solver)
                channel_matrix.set(source_point, point, channel)

                # Log channel power
                channel_power = np.linalg.norm(channel, 'fro')**2
                channel_stats['total_succeeded'] += 1
                channel_stats['by_source'][source_name]['succeeded'] += 1
                channel_stats['by_source'][source_name]['powers'].append(channel_power)
                channel_stats['channel_powers'].append({
                    'source': source_name,
                    'dest': (grid_x, grid_y),
                    'power': channel_power
                })
            except Exception as e:
                import traceback
                if _is_oom_exception(e):
                    print(f"\n{'='*60}")
                    print(f"FATAL: Dr.Jit out of memory at {source_name}→Grid_{grid_x}_{grid_y}")
                    print(f"Source: {source_actor.name} at {source_point}, array={source_actor.rows}x{source_actor.cols}")
                    print(f"Dest: Grid_{grid_x}_{grid_y} at ({point['x']},{point['y']}), array={grid_actor.rows}x{grid_actor.cols}")
                    print(f"Top-level exception: {type(e).__name__}: {e}")
                    print(f"Underlying cause walked via __cause__/__context__")
                    print(f"Hint: lower --max_num_paths_per_src (current {sionna_globals['max_num_paths_per_src']}) "
                          f"or --samples_per_src (current {sionna_globals['samples_per_src']}), "
                          f"or reduce MAX_*_ANT_PER_CALL (current {MAX_TX_ANT_PER_CALL}/{MAX_RX_ANT_PER_CALL})")
                    print(f"{'='*60}")
                    raise
                channel_stats['total_failed'] += 1
                channel_stats['by_source'][source_name]['failed'] += 1

                # Track error types
                error_type = f"{type(e).__name__}: {str(e)[:100]}"
                channel_stats['error_types'][error_type] = channel_stats['error_types'].get(error_type, 0) + 1
                channel_stats['by_source'][source_name]['error_types'][error_type] = \
                    channel_stats['by_source'][source_name]['error_types'].get(error_type, 0) + 1

                # Print detailed traceback for first few errors
                if channel_stats['errors_logged'] < MAX_DETAILED_ERRORS:
                    channel_stats['errors_logged'] += 1
                    print(f"\n{'='*60}")
                    print(f"ERROR #{channel_stats['errors_logged']}: {source_name}→Grid_{grid_x}_{grid_y}")
                    print(f"Source: {source_actor.name} at {source_point}, array={source_actor.rows}x{source_actor.cols}")
                    print(f"Dest: Grid_{grid_x}_{grid_y} at ({point['x']},{point['y']}), array={grid_actor.rows}x{grid_actor.cols}")
                    print(f"Exception: {type(e).__name__}: {e}")
                    print("Traceback:")
                    traceback.print_exc()
                    print(f"{'='*60}\n")

                # Ensure the actors are removed so the scene stays clean for the next iteration
                for actor_name in (source_actor.name, grid_actor.name):
                    try:
                        scene.remove(actor_name)
                    except Exception:
                        pass

        # Mark this grid point as processed and check for checkpoint
        processed_indices.add(grid_idx)
        points_since_checkpoint += 1

        if points_since_checkpoint >= CHECKPOINT_INTERVAL:
            save_checkpoint(channel_matrix, processed_indices, checkpoint_path)
            points_since_checkpoint = 0

    # Final checkpoint save
    if points_since_checkpoint > 0:
        save_checkpoint(channel_matrix, processed_indices, checkpoint_path)

    del scene, p_solver
    dr.sync_thread()
    dr.flush_malloc_cache()
    gc.collect()

    # Print comprehensive channel generation summary
    print(f"\n{'='*60}")
    print(f"CHANNEL GENERATION STATISTICS")
    print(f"{'='*60}")
    print(f"\nOverall Statistics:")
    print(f"  Total attempted: {channel_stats['total_attempted']}")
    print(f"  Total blocked by buildings: {channel_stats['total_blocked']}")
    print(f"  Total succeeded: {channel_stats['total_succeeded']}")
    print(f"  Total failed: {channel_stats['total_failed']}")
    print(f"  Success rate: {100*channel_stats['total_succeeded']/max(1, channel_stats['total_attempted']):.1f}%")

    print(f"\nPer-Source Statistics:")
    for source_name, stats in channel_stats['by_source'].items():
        print(f"  {source_name}:")
        print(f"    Attempted: {stats['attempted']}")
        print(f"    Blocked: {stats['blocked']}")
        print(f"    Succeeded: {stats['succeeded']}")
        print(f"    Failed: {stats['failed']}")
        if stats['succeeded'] > 0:
            success_rate = 100 * stats['succeeded'] / stats['attempted']
            print(f"    Success rate: {success_rate:.1f}%")

            powers = np.array(stats['powers'])
            print(f"    Channel power stats:")
            print(f"      Mean: {np.mean(powers):.3e}")
            print(f"      Median: {np.median(powers):.3e}")
            print(f"      Min: {np.min(powers):.3e}")
            print(f"      Max: {np.max(powers):.3e}")
            print(f"      Std: {np.std(powers):.3e}")
        if stats['failed'] > 0 and stats['error_types']:
            print(f"    Error types:")
            for err_type, count in sorted(stats['error_types'].items(), key=lambda x: -x[1])[:5]:
                print(f"      {count:6d}x {err_type}")

    # Print overall error summary
    if channel_stats['error_types']:
        print(f"\nOverall Error Summary (top 10):")
        for err_type, count in sorted(channel_stats['error_types'].items(), key=lambda x: -x[1])[:10]:
            print(f"  {count:6d}x {err_type}")

    # Analyze P→R line patterns if receivers exist
    if len(receivers) > 0 and len(ris_points) > 0:
        print(f"\nP→R Line Analysis:")
        ris = ris_points[0]

        for i, receiver in enumerate(receivers):
            print(f"  P1→R{i+1} line analysis:")

            # Collect channels along and off the line
            on_line_powers = []
            off_line_powers = []

            for ch_data in channel_stats['channel_powers']:
                if ch_data['source'] == 'P1':
                    gx, gy = ch_data['dest']
                    point = {'x': gx * situation['resolution'], 'y': gy * situation['resolution']}

                    # Check if point is on P→R line
                    vec_pr = np.array([receiver['x'] - ris['x'], receiver['y'] - ris['y']])
                    vec_pp = np.array([point['x'] - ris['x'], point['y'] - ris['y']])

                    # Compute perpendicular distance to line
                    if np.linalg.norm(vec_pr) > 0:
                        proj = np.dot(vec_pp, vec_pr) / np.linalg.norm(vec_pr)**2
                        if 0 <= proj <= 1:
                            closest_point = vec_pr * proj
                            perp_dist = np.linalg.norm(vec_pp - closest_point)

                            if perp_dist < situation['resolution'] * 0.5:
                                on_line_powers.append(ch_data['power'])
                            elif perp_dist < situation['resolution'] * 3:
                                off_line_powers.append(ch_data['power'])

            if len(on_line_powers) > 0 and len(off_line_powers) > 0:
                on_line_powers = np.array(on_line_powers)
                off_line_powers = np.array(off_line_powers)

                print(f"    On-line channels: {len(on_line_powers)}")
                print(f"      Mean power: {np.mean(on_line_powers):.3e}")
                print(f"      Median power: {np.median(on_line_powers):.3e}")

                print(f"    Off-line nearby channels: {len(off_line_powers)}")
                print(f"      Mean power: {np.mean(off_line_powers):.3e}")
                print(f"      Median power: {np.median(off_line_powers):.3e}")

                ratio = np.mean(off_line_powers) / np.mean(on_line_powers)
                print(f"    Power ratio (off/on): {ratio:.2f}x")

    transmitter_key = channel_matrix._point_to_key(transmitter)
    ris_keys = [channel_matrix._point_to_key(rp) for rp in ris_points]

    total_from_T = len(channel_matrix.data.get(transmitter_key, {}))

    print(f"\n{'='*60}")
    print(f"Completed scenario: {simulation_name}")
    print(f"  Channels from T: {total_from_T}")
    for i, ris_key in enumerate(ris_keys):
        total_from_P = len(channel_matrix.data.get(ris_key, {}))
        print(f"  Channels from P{i+1}: {total_from_P}")
    total_channels = sum(len(dests) for dests in channel_matrix.data.values())
    print(f"  Total channels: {total_channels}")
    print(f"{'='*60}")

    return channel_matrix

def main():
    """Main function to compute all channel matrices."""
    # Parse CLI arguments and update sionna_globals BEFORE any usage
    args = parse_args()
    update_globals_from_args(args)

    # Parse subsquare parameter
    subsquare = parse_subsquare(args.subsquare)

    # Compute output directory with parameters in name
    output_dir = (
        f"heatmap/channel_matrices_K{sionna_globals['K']}_N{sionna_globals['N']}"
        f"_depth{sionna_globals['max_depth']}_los{sionna_globals['los']}"
    )
    os.makedirs(output_dir, exist_ok=True)

    print("="*60)
    print("SIONNA CHANNEL MATRIX COMPUTATION")
    print("="*60)
    print(f"Parameters:")
    print(f"  K (antennas): {sionna_globals['K']}")
    print(f"  N (RIS elements): {sionna_globals['N']}")
    print(f"  max_depth: {sionna_globals['max_depth']}")
    print(f"  los: {sionna_globals['los']}")
    print(f"  specular_reflection: {sionna_globals['specular_reflection']}")
    print(f"  diffuse_reflection: {sionna_globals['diffuse_reflection']}")
    print(f"  refraction: {sionna_globals['refraction']}")
    print(f"  seed: {sionna_globals['seed']}")
    print(f"  subsquare: {subsquare if subsquare else 'None (full map)'}")
    print(f"  Output directory: {output_dir}")
    print(f"  File pattern: sionna_channels_<situation>_K{sionna_globals['K']}_N{sionna_globals['N']}_...npz")
    print("="*60)

    processed_scenarios = []

    for situation in situations:
        simulation_name = situation['simulation_name']
        if not situation['calculate']:
            print(f"\nSkipping {simulation_name} (calculate=False)")
            continue

        individual_file = os.path.join(
            output_dir,
            f"sionna_channels_{simulation_name}_K{sionna_globals['K']}_N{sionna_globals['N']}"
            f"_depth{sionna_globals['max_depth']}_los{sionna_globals['los']}.npz"
        )
        if os.path.exists(individual_file):
            print(f"\nSkipping {simulation_name} (file already exists: {individual_file})")
            processed_scenarios.append(simulation_name)
            continue

        channel_matrix = compute_channels_for_scenario(situation, output_dir, subsquare)
        if channel_matrix is not None:
            print(f"\n{'='*60}")
            print(f"Saving results for {simulation_name}...")
            print(f"{'='*60}")

            np.savez(
                individual_file,
                channel_matrix=np.array([channel_matrix], dtype=object)
            )

            file_size_mb = os.path.getsize(individual_file) / (1024 * 1024)
            print(f"✓ Saved to {individual_file}")
            print(f"  File size: {file_size_mb:.2f} MB")
            processed_scenarios.append(simulation_name)

            # Remove checkpoint file after successful save
            checkpoint_path = get_checkpoint_path(situation, output_dir)
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)
                print(f"✓ Removed checkpoint file")

    print(f"\n{'='*60}")
    if processed_scenarios:
        print(f"✓ Successfully processed {len(processed_scenarios)} scenario(s):")
        for name in processed_scenarios:
            print(f"  - {name}")
        total_size_mb = sum(
            os.path.getsize(
                os.path.join(
                    output_dir,
                    f"sionna_channels_{name}_K{sionna_globals['K']}_N{sionna_globals['N']}"
                    f"_depth{sionna_globals['max_depth']}_los{sionna_globals['los']}.npz"
                )
            ) / (1024 * 1024)
            for name in processed_scenarios
        )
        print(f"  Total file size: {total_size_mb:.2f} MB")
    else:
        print("⚠ No scenarios were processed")
    print("="*60)
    print("Complete!")

if __name__ == "__main__":
    main()

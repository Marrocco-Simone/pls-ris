"""Batched variant of raytracing_streaks_vs_rings_sionna.py.

Differences:
  * All RX positions of a sweep are added to the scene at once, and a SINGLE
    PathSolver call covers the whole sweep. Much faster, and — more important
    here — lets you verify by eye that orientations are correct.
  * A top-down render of the scene (with TX, all RX, and their orientation
    arrows) is saved next to the data plot so you can sanity-check the setup.

Uses the CORRECT Sionna orientation convention (radians in slot 0 = yaw).
See raytracing_streaks_vs_rings_sionna_batch_wrong.py and
SIONNA_ORIENTATION_BUG.md for the buggy reproducer and the explanation.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--n_angle', type=int, default=100)
    p.add_argument('--n_dist', type=int, default=100)
    p.add_argument('--radius', type=float, default=8.0)
    p.add_argument('--theta_min', type=float, default=45.0)
    p.add_argument('--theta_max', type=float, default=135.0)
    p.add_argument('--angle_deg', type=float, default=60.0)
    p.add_argument('--r_min', type=float, default=2.0)
    p.add_argument('--r_max', type=float, default=15.0)
    p.add_argument('--max_depth', type=int, default=2)
    p.add_argument('--free_space', action='store_true')
    p.add_argument('--fixed_orientation', action='store_true')
    p.add_argument('--per_rx_mode', action='store_true',
                   help='Diagnostic: instead of one solver call for all RXs, '
                        'add+solve+remove one RX at a time (replicates the non-batch script).')
    p.add_argument('--output',
                   default=str(THIS_DIR / 'raytracing_streaks_vs_rings_sionna_batch.pdf'))
    return p.parse_args()


_ARGS = _parse_args()

import drjit as dr  # type: ignore  # noqa: E402
try:
    dr.set_backend('cuda' if _ARGS.gpu else 'cpu')
except Exception:
    pass
dr.set_expand_threshold(1024 * 1024 * 1024)

from sionna.rt import (  # type: ignore  # noqa: E402
    load_scene, PlanarArray, Transmitter, Receiver, PathSolver, Camera, mi,
)


WAVELENGTH = 0.125
SPEED_OF_LIGHT = 299_792_458.0
FREQUENCY = SPEED_OF_LIGHT / WAVELENGTH
K = _ARGS.K
L = 20.0
TX_XY = (6.0, 3.0)
TX_Z = 1.0
H_RX = 1.0

SCENE_DIR = PROJECT_ROOT / 'mesh_scene'
SCENE_PATH = SCENE_DIR / 'streaks_vs_rings_sionna.xml'
SCENE_PATH_FREE = SCENE_DIR / 'streaks_vs_rings_sionna_free_space.xml'


def _scene_preamble() -> str:
    return '''<scene version="2.1.0">
\t<integrator type="path" id="elm__0" name="elm__0">
\t\t<integer name="max_depth" value="12" />
\t</integrator>

\t<bsdf type="diffuse" id="mat-itu_concrete" name="mat-itu_concrete">
\t\t<rgb value="1.000000 0.000000 0.300000" name="reflectance" />
\t</bsdf>
\t<bsdf type="diffuse" id="mat-itu_marble" name="mat-itu_marble">
\t\t<rgb value="0.284233 0.146437 0.061892" name="reflectance" />
\t</bsdf>

\t<emitter type="constant" id="World" name="World">
\t\t<rgb value="1.000000 1.000000 1.000000" name="radiance" />
\t</emitter>

'''


def _build_scene_xml_free_space() -> str:
    return _scene_preamble() + '</scene>\n'


def _build_scene_xml() -> str:
    floor_scale = L / 20.0
    half_thick = 0.05
    half_len = L / 2.0
    half_h = 1.5
    return _scene_preamble() + f'''\t<shape type="ply" id="mesh-Piano" name="mesh-Piano">
\t\t<string name="filename" value="meshes/Piano.ply" />
\t\t<boolean name="face_normals" value="true" />
\t\t<ref id="mat-itu_concrete" name="bsdf" />
\t\t<transform name="to_world">
\t\t\t<scale x="{floor_scale}" y="{floor_scale}" z="1.0" />
\t\t</transform>
\t</shape>

\t<shape type="ply" id="mesh-wall_right" name="mesh-wall_right">
\t\t<string name="filename" value="custom/meshes/Cube.ply" />
\t\t<boolean name="face_normals" value="true" />
\t\t<ref id="mat-itu_marble" name="bsdf" />
\t\t<transform name="to_world">
\t\t\t<scale x="{half_thick}" y="{half_len}" z="{half_h}" />
\t\t\t<translate x="{L}" y="{half_len}" z="{half_h}" />
\t\t</transform>
\t</shape>

\t<shape type="ply" id="mesh-wall_top" name="mesh-wall_top">
\t\t<string name="filename" value="custom/meshes/Cube.ply" />
\t\t<boolean name="face_normals" value="true" />
\t\t<ref id="mat-itu_marble" name="bsdf" />
\t\t<transform name="to_world">
\t\t\t<scale x="{half_len}" y="{half_thick}" z="{half_h}" />
\t\t\t<translate x="{half_len}" y="{L}" z="{half_h}" />
\t\t</transform>
\t</shape>

</scene>
'''


def _ensure_scene() -> str:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    if _ARGS.free_space:
        SCENE_PATH_FREE.write_text(_build_scene_xml_free_space())
        return str(SCENE_PATH_FREE)
    SCENE_PATH.write_text(_build_scene_xml())
    return str(SCENE_PATH)


def _yaw_deg(from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> float:
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    return float(np.degrees(np.arctan2(dy, dx)))


def _rx_yaw_for(rx_xy: Tuple[float, float]) -> float:
    if _ARGS.fixed_orientation:
        return -90.0
    return _yaw_deg(rx_xy, TX_XY)


def _set_arrays(scene):
    scene.tx_array = PlanarArray(num_rows=1, num_cols=K,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=1, num_cols=K,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')


def _make_scene():
    scene = load_scene(_ensure_scene())
    scene.frequency = FREQUENCY
    _set_arrays(scene)
    tx = Transmitter('T',
                     position=mi.Point3f([TX_XY[0], TX_XY[1], TX_Z]),
                     orientation=mi.Point3f([float(np.radians(90.0)), 0.0, 0.0]))
    scene.add(tx)
    return scene


def _build_scene_with_actors(rx_positions: List[Tuple[float, float]]):
    scene = _make_scene()
    rx_yaws: List[float] = []
    for i, (rx_x, rx_y) in enumerate(rx_positions):
        rx_yaw = _rx_yaw_for((rx_x, rx_y))
        rx_yaws.append(rx_yaw)
        scene.add(Receiver(
            f'R{i}',
            position=mi.Point3f([float(rx_x), float(rx_y), H_RX]),
            orientation=mi.Point3f([float(np.radians(rx_yaw)), 0.0, 0.0]),
        ))
    return scene, rx_yaws


def _power_per_rx_one_at_a_time(rx_positions):
    """Replicates the per-call (non-batch) loop: add ONE RX, solve, remove."""
    scene = _make_scene()
    p_solver = PathSolver()
    powers = np.zeros(len(rx_positions))
    rx_yaws: List[float] = []
    for i, (rx_x, rx_y) in enumerate(rx_positions):
        rx_yaw = _rx_yaw_for((rx_x, rx_y))
        rx_yaws.append(rx_yaw)
        scene.add(Receiver(
            'R',
            position=mi.Point3f([float(rx_x), float(rx_y), H_RX]),
            orientation=mi.Point3f([float(np.radians(rx_yaw)), 0.0, 0.0]),
        ))
        paths = p_solver(scene=scene, max_depth=_ARGS.max_depth, los=True,
                         specular_reflection=True, diffuse_reflection=False,
                         refraction=False, synthetic_array=False, seed=1)
        a, _ = paths.cir(normalize_delays=True, out_type='numpy')
        h = np.sum(a, axis=-2)
        h = np.squeeze(h)
        powers[i] = float(np.sum(np.abs(h) ** 2))
        scene.remove('R')
    return scene, powers, rx_yaws


def _power_per_rx(scene, p_solver: PathSolver) -> np.ndarray:
    paths = p_solver(scene=scene, max_depth=_ARGS.max_depth, los=True,
                     specular_reflection=True, diffuse_reflection=False,
                     refraction=False, synthetic_array=False, seed=1)
    a, _ = paths.cir(normalize_delays=True, out_type='numpy')
    h = np.sum(a, axis=-2)
    # h shape: (num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps)
    h = np.squeeze(h, axis=-1) if h.shape[-1] == 1 else h
    if h.ndim >= 4:
        # collapse tx dimension (single TX)
        h = h[:, :, 0] if h.shape[2] == 1 else h.reshape(h.shape[0], h.shape[1], -1)
    return np.sum(np.abs(h) ** 2, axis=tuple(range(1, h.ndim)))


def _circle_positions(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    angles = np.linspace(np.radians(_ARGS.theta_min),
                         np.radians(_ARGS.theta_max), n)
    return (np.degrees(angles),
            TX_XY[0] + _ARGS.radius * np.cos(angles),
            TX_XY[1] + _ARGS.radius * np.sin(angles))


def _radial_positions(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.radians(_ARGS.angle_deg)
    radii = np.linspace(_ARGS.r_min, _ARGS.r_max, n)
    return radii, TX_XY[0] + radii * np.cos(a), TX_XY[1] + radii * np.sin(a)


def _render_scene_to_file(scene, out_path: str, title: str):
    """Top-down Sionna render of the scene with all actors."""
    cam = Camera(
        position=mi.Point3f([L / 2.0, L / 2.0, 35.0]),
        look_at=mi.Point3f([L / 2.0, L / 2.0, 0.0]),
    )
    scene.render_to_file(camera=cam, filename=out_path,
                         resolution=[900, 900], num_samples=64)
    print(f'  rendered {title} -> {out_path}')


def _apply_power_ylim(ax, y_db: np.ndarray, min_span_db: float = 1.0):
    y = np.asarray(y_db)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return
    lo, hi = float(np.min(y)), float(np.max(y))
    if hi - lo < min_span_db:
        mid = 0.5 * (lo + hi)
        ax.set_ylim(mid - min_span_db / 2, mid + min_span_db / 2)


def main():
    print(f'Frequency: {FREQUENCY/1e9:.3f} GHz  (lambda = {WAVELENGTH} m)')
    print(f'K = {K}, max_depth = {_ARGS.max_depth}, '
          f'fixed_orientation = {_ARGS.fixed_orientation}, '
          f'free_space = {_ARGS.free_space}')

    p_solver = PathSolver()
    out_dir = Path(_ARGS.output).parent
    out_stem = Path(_ARGS.output).stem
    render_a_path = str(out_dir / f'{out_stem}_scene_angular.png')
    render_r_path = str(out_dir / f'{out_stem}_scene_radial.png')

    # ---- Angular sweep ----
    a_deg, ax_x, ax_y = _circle_positions(_ARGS.n_angle)
    rx_list_a = list(zip(ax_x.tolist(), ax_y.tolist()))
    if _ARGS.per_rx_mode:
        print(f'Angular sweep: per-RX mode, {len(rx_list_a)} solver calls...')
        scene_a, pA, yaws_a = _power_per_rx_one_at_a_time(rx_list_a)
        # rebuild scene with all RXs just for the render
        scene_a_render, _ = _build_scene_with_actors(rx_list_a)
        _render_scene_to_file(scene_a_render, render_a_path, 'angular sweep')
    else:
        print(f'Angular sweep: batched, {len(rx_list_a)} receivers in one call...')
        scene_a, yaws_a = _build_scene_with_actors(rx_list_a)
        _render_scene_to_file(scene_a, render_a_path, 'angular sweep')
        pA = _power_per_rx(scene_a, p_solver)

    # ---- Radial sweep ----
    radii, dx_x, dx_y = _radial_positions(_ARGS.n_dist)
    rx_list_r = list(zip(dx_x.tolist(), dx_y.tolist()))
    if _ARGS.per_rx_mode:
        print(f'Radial sweep: per-RX mode, {len(rx_list_r)} solver calls...')
        scene_r, pD, yaws_r = _power_per_rx_one_at_a_time(rx_list_r)
        scene_r_render, _ = _build_scene_with_actors(rx_list_r)
        _render_scene_to_file(scene_r_render, render_r_path, 'radial sweep')
    else:
        print(f'Radial sweep: batched, {len(rx_list_r)} receivers in one call...')
        scene_r, yaws_r = _build_scene_with_actors(rx_list_r)
        _render_scene_to_file(scene_r, render_r_path, 'radial sweep')
        pD = _power_per_rx(scene_r, p_solver)

    # ---- Plot ----
    fig, axs = plt.subplots(2, 2, figsize=(15, 11))

    axs[0, 0].imshow(mpimg.imread(render_a_path))
    axs[0, 0].set_title(f'(A) Angular sweep — fixed_orientation={_ARGS.fixed_orientation}')
    axs[0, 0].axis('off')

    ax = axs[0, 1]
    pA_db = 10 * np.log10(np.maximum(pA, 1e-30))
    ax.plot(a_deg, pA_db, color='C0')
    ax.set_xlabel('angle around TX [deg]')
    ax.set_ylabel('channel power [dB]')
    ax.set_title(f'STREAKS — angular sweep, K={K}, depth={_ARGS.max_depth}')
    ax.grid(alpha=0.3)
    _apply_power_ylim(ax, pA_db)

    axs[1, 0].imshow(mpimg.imread(render_r_path))
    axs[1, 0].set_title(f'(B) Radial sweep — fixed_orientation={_ARGS.fixed_orientation}')
    axs[1, 0].axis('off')

    ax = axs[1, 1]
    pD_db = 10 * np.log10(np.maximum(pD, 1e-30))
    ax.plot(radii, pD_db, color='C0')
    ax.set_xlabel('distance from TX [m]')
    ax.set_ylabel('channel power [dB]')
    ax.set_title(f'RINGS — radial sweep, K={K}, depth={_ARGS.max_depth}')
    ax.grid(alpha=0.3)
    _apply_power_ylim(ax, pD_db)

    plt.tight_layout()
    plt.savefig(_ARGS.output, dpi=200, bbox_inches='tight')
    print(f'Saved {_ARGS.output}')
    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()

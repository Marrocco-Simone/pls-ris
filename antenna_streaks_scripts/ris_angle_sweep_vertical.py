"""Sweep RIS yaw for a VERTICAL RIS panel with angle-of-incidence attenuation.

Same setup as ris_angle_sweep.py (T, P, R from the "Single Reflection" scene,
no buildings, max_depth=0), with two real-world RIS effects added:

  1. The RIS is a vertical planar surface. From the Sionna RT docs
     (https://nvlabs.github.io/sionna/rt/api/antenna_array.html):
         "The antennas of a planar array are regularly spaced, located in
          the y-z plane."
     So broadside is +x in the local frame. The Sionna rotation convention
     (em_primer.html, eq. (3)) is R(alpha, beta, gamma) = Rz(a) Ry(b) Rx(g),
     yaw-pitch-roll. With only yaw (alpha) set, the panel rotates around
     z and the elements remain in a vertical plane — i.e. exactly a wall-
     mounted RIS. TX and RX are 1xK horizontal ULAs (cols along local y,
     so after yaw they form a horizontal line at z = 1.5 m).

  2. Each leg picks up an angle-of-incidence loss of sqrt(cos^3(theta)),
     where theta is the angle between the RIS normal and the incident (or
     reflected) ray. Since the cascade uses an identity RIS reflection
     (P = I), the combined gain |sum(G I H)|^2 carries a factor
     cos^3(theta_in) * cos^3(theta_out). When the RIS faces away from a
     node (cos < 0) that leg contributes zero power.

Power metric: matches sionna_channel_power_heatmap.py but over the full
matrix instead of just the first row: |sum(H_eff)|^2 (coherent sum of all
channel coefficients), in dB.

For sanity-checking the geometry, a top-down Sionna render is produced at the
middle of the yaw sweep and embedded in the output PDF.
"""

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--K', type=int, default=4, help='TX/RX antennas (1xK ULA)')
    p.add_argument('--N', type=int, default=36, help='RIS elements (sqrt(N) x sqrt(N))')
    p.add_argument('--step_deg', type=float, default=5.0)
    p.add_argument('--frequency', type=float, default=3.5e9)
    p.add_argument('--ris_pitch_deg', type=float, default=0.0,
                   help='Extra pitch (beta) applied to the RIS in both the sweep '
                        'and the render. Default 0 = vertical panel. Set to 90 '
                        'to lay the panel horizontal as a sanity check.')
    p.add_argument('--output',
                   default=str(THIS_DIR / 'ris_angle_sweep_vertical.pdf'))
    return p.parse_args()


_ARGS = _parse_args()

import drjit as dr  # noqa: E402
try:
    dr.set_backend('cuda' if _ARGS.gpu else 'cpu')
except Exception:
    pass
dr.set_expand_threshold(1024 * 1024 * 1024)

from sionna.rt import (  # noqa: E402
    load_scene, PlanarArray, Transmitter, Receiver, PathSolver, Camera, mi,
)


T_XY = (3.0, 3.0)
P_XY = (7.0, 9.0)
R_XY = (16.0, 11.0)
Z = 1.5

K = _ARGS.K
N = _ARGS.N
N_ROWS = int(np.sqrt(N))
N_COLS = int(np.sqrt(N))
assert N_ROWS * N_COLS == N, f'N={N} must be a perfect square'

SCENE_DIR = PROJECT_ROOT / 'mesh_scene'
SCENE_PATH = SCENE_DIR / 'ris_angle_sweep_vertical_free_space.xml'


def _build_scene_xml() -> str:
    return '''<scene version="2.1.0">
\t<integrator type="path" id="elm__0" name="elm__0">
\t\t<integer name="max_depth" value="0" />
\t</integrator>
\t<emitter type="constant" id="World" name="World">
\t\t<rgb value="1.000000 1.000000 1.000000" name="radiance" />
\t</emitter>
</scene>
'''


def _ensure_scene() -> str:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    SCENE_PATH.write_text(_build_scene_xml())
    return str(SCENE_PATH)


def _yaw_toward(from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> float:
    return float(np.arctan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0]))


def _cos_incidence(ris_xy: Tuple[float, float],
                   other_xy: Tuple[float, float],
                   ris_yaw_rad: float) -> float:
    """cos(theta) between the RIS normal (yaw direction) and the line from the
    RIS to `other_xy`. Negative when `other_xy` is behind the panel."""
    dx = other_xy[0] - ris_xy[0]
    dy = other_xy[1] - ris_xy[1]
    d = np.hypot(dx, dy)
    if d == 0.0:
        return 0.0
    nx, ny = np.cos(ris_yaw_rad), np.sin(ris_yaw_rad)
    return float((dx * nx + dy * ny) / d)


def _compute_channel(scene, p_solver: PathSolver,
                     tx_pos, tx_orient, tx_rows, tx_cols,
                     rx_pos, rx_orient, rx_rows, rx_cols) -> np.ndarray:
    """tx_orient/rx_orient are (alpha, beta, gamma) tuples in radians."""
    scene.tx_array = PlanarArray(num_rows=tx_rows, num_cols=tx_cols,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=rx_rows, num_cols=rx_cols,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')

    tx = Transmitter('T', position=mi.Point3f(list(tx_pos)),
                     orientation=mi.Point3f([float(tx_orient[0]),
                                            float(tx_orient[1]),
                                            float(tx_orient[2])]))
    rx = Receiver('R', position=mi.Point3f(list(rx_pos)),
                  orientation=mi.Point3f([float(rx_orient[0]),
                                          float(rx_orient[1]),
                                          float(rx_orient[2])]))
    scene.add(tx)
    scene.add(rx)
    try:
        paths = p_solver(
            scene=scene,
            max_depth=0,
            los=True,
            specular_reflection=False,
            diffuse_reflection=False,
            refraction=False,
            synthetic_array=False,
            seed=1,
        )
        a, _ = paths.cir(normalize_delays=True, out_type='numpy')
        h = np.squeeze(np.sum(a, axis=-2))
        if h.ndim > 2:
            h = h.reshape(h.shape[-2], h.shape[-1])
    finally:
        scene.remove('T')
        scene.remove('R')
    return h


def _render_scene(out_path: str, ris_orient_rad, tx_yaw_rad: float,
                  rx_yaw_rad: float):
    """Render T, P, R with an oblique camera. `ris_orient_rad` is a 3-tuple
    (alpha, beta, gamma) = (yaw, pitch, roll) for the RIS — useful to toggle
    pitch = pi/2 and check that the panel really is vertical by default."""
    scene = load_scene(_ensure_scene())
    scene.frequency = _ARGS.frequency

    scene.tx_array = PlanarArray(num_rows=1, num_cols=K,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=N_ROWS, num_cols=N_COLS,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern='iso', polarization='V')
    scene.add(Transmitter('T',
                          position=mi.Point3f([T_XY[0], T_XY[1], Z]),
                          orientation=mi.Point3f([float(tx_yaw_rad), 0.0, 0.0])))
    scene.add(Receiver('P',
                       position=mi.Point3f([P_XY[0], P_XY[1], Z]),
                       orientation=mi.Point3f([float(ris_orient_rad[0]),
                                              float(ris_orient_rad[1]),
                                              float(ris_orient_rad[2])])))
    scene.add(Receiver('R',
                       position=mi.Point3f([R_XY[0], R_XY[1], Z]),
                       orientation=mi.Point3f([float(rx_yaw_rad), 0.0, 0.0])))

    cx = (T_XY[0] + P_XY[0] + R_XY[0]) / 3.0
    cy = (T_XY[1] + P_XY[1] + R_XY[1]) / 3.0
    cam = Camera(position=mi.Point3f([cx - 12.0, cy - 12.0, 9.0]),
                 look_at=mi.Point3f([cx, cy, Z]))
    scene.render_to_file(camera=cam, filename=out_path,
                         resolution=[1100, 900], num_samples=64)
    print(f'  rendered -> {out_path}')


def main():
    scene_path = _ensure_scene()
    print(f'Scene: {scene_path}')
    print(f'K={K}, N={N} ({N_ROWS}x{N_COLS}), step={_ARGS.step_deg} deg')
    print('RIS panel: VERTICAL (default Sionna y-z local plane); '
          'per-leg attenuation = sqrt(cos^3(theta))')

    scene = load_scene(scene_path)
    scene.frequency = _ARGS.frequency
    p_solver = PathSolver()

    tx_yaw = _yaw_toward(T_XY, P_XY)
    rx_yaw = _yaw_toward(R_XY, P_XY)
    yaw_face_t = _yaw_toward(P_XY, T_XY)
    yaw_face_r = _yaw_toward(P_XY, R_XY)

    a0 = np.degrees(yaw_face_t)
    a1 = np.degrees(yaw_face_r)
    if a1 - a0 > 180:
        a1 -= 360
    elif a1 - a0 < -180:
        a1 += 360
    step = _ARGS.step_deg if a1 >= a0 else -_ARGS.step_deg
    n_steps = int(np.floor((a1 - a0) / step)) + 1
    yaws_deg = a0 + step * np.arange(n_steps)
    if abs(yaws_deg[-1] - a1) > 1e-6:
        yaws_deg = np.append(yaws_deg, a1)

    print(f'TX yaw (toward P): {np.degrees(tx_yaw):.2f} deg')
    print(f'RX yaw (toward P): {np.degrees(rx_yaw):.2f} deg')
    print(f'RIS yaw sweep: {a0:.2f} deg (face T) -> {a1:.2f} deg (face R), '
          f'{len(yaws_deg)} samples')

    ris_pitch_rad = float(np.radians(_ARGS.ris_pitch_deg))
    middle_yaw_deg = float(yaws_deg[len(yaws_deg) // 2])
    middle_yaw_rad = float(np.radians(middle_yaw_deg))
    render_path = str(Path(_ARGS.output).with_suffix('').as_posix() + '_scene.png')
    print(f'Rendering scene at RIS yaw = {middle_yaw_deg:.2f} deg, '
          f'pitch = {_ARGS.ris_pitch_deg:.1f} deg ...')
    _render_scene(render_path, (middle_yaw_rad, ris_pitch_rad, 0.0),
                  tx_yaw, rx_yaw)

    # ---- Sweep ----
    powers_raw = np.zeros(len(yaws_deg))
    powers_att = np.zeros(len(yaws_deg))
    h_norms = np.zeros(len(yaws_deg))
    g_norms = np.zeros(len(yaws_deg))
    cos_in_arr = np.zeros(len(yaws_deg))
    cos_out_arr = np.zeros(len(yaws_deg))

    for i, yaw_deg in enumerate(tqdm(yaws_deg, desc='RIS yaw sweep')):
        ris_yaw = float(np.radians(yaw_deg))
        ris_orient = (ris_yaw, ris_pitch_rad, 0.0)

        H = _compute_channel(
            scene, p_solver,
            tx_pos=(T_XY[0], T_XY[1], Z), tx_orient=(tx_yaw, 0.0, 0.0),
            tx_rows=1, tx_cols=K,
            rx_pos=(P_XY[0], P_XY[1], Z), rx_orient=ris_orient,
            rx_rows=N_ROWS, rx_cols=N_COLS,
        )
        G = _compute_channel(
            scene, p_solver,
            tx_pos=(P_XY[0], P_XY[1], Z), tx_orient=ris_orient,
            tx_rows=N_ROWS, tx_cols=N_COLS,
            rx_pos=(R_XY[0], R_XY[1], Z), rx_orient=(rx_yaw, 0.0, 0.0),
            rx_rows=1, rx_cols=K,
        )

        cos_in = _cos_incidence(P_XY, T_XY, ris_yaw)
        cos_out = _cos_incidence(P_XY, R_XY, ris_yaw)
        cos_in_arr[i] = cos_in
        cos_out_arr[i] = cos_out
        att_in = np.sqrt(max(cos_in, 0.0) ** 3)
        att_out = np.sqrt(max(cos_out, 0.0) ** 3)

        H_mat = H.reshape(N, K) if H.shape != (N, K) else H
        G_mat = G.reshape(K, N) if G.shape != (K, N) else G

        # P = I (identity reflection): H_eff = G I H = G H. Power metric is
        # |sum of all H_eff entries|^2 (same style as
        # sionna_channel_power_heatmap.py, but over the full matrix).
        H_eff_raw = G_mat @ H_mat
        powers_raw[i] = float(np.abs(np.sum(H_eff_raw)) ** 2)
        H_eff_att = (att_out * G_mat) @ (att_in * H_mat)
        powers_att[i] = float(np.abs(np.sum(H_eff_att)) ** 2)

        h_norms[i] = float(np.abs(np.sum(att_in * H_mat)) ** 2)
        g_norms[i] = float(np.abs(np.sum(att_out * G_mat)) ** 2)

    def _to_db(p: np.ndarray) -> np.ndarray:
        out = np.full_like(p, np.nan, dtype=float)
        mask = p > 0
        out[mask] = 10 * np.log10(p[mask])
        return out

    raw_db = _to_db(powers_raw)
    att_db = _to_db(powers_att)
    h_db = _to_db(h_norms)
    g_db = _to_db(g_norms)

    # ---- Plot ----
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2)

    ax_render = fig.add_subplot(gs[0, 0])
    ax_render.imshow(mpimg.imread(render_path))
    pitch_tag = (f'pitch={_ARGS.ris_pitch_deg:.0f} deg'
                 if _ARGS.ris_pitch_deg != 0.0 else 'pitch=0 (vertical)')
    ax_render.set_title(f'Scene render @ RIS yaw={middle_yaw_deg:.1f} deg, '
                        f'{pitch_tag}')
    ax_render.axis('off')

    ax_geom = fig.add_subplot(gs[0, 1])
    ax_geom.set_aspect('equal')
    ax_geom.plot(*T_XY, 'go', markersize=10, label='T')
    ax_geom.plot(*P_XY, 'rs', markersize=10, label='P (RIS)')
    ax_geom.plot(*R_XY, 'b^', markersize=10, label='R')
    ax_geom.plot([T_XY[0], P_XY[0], R_XY[0]], [T_XY[1], P_XY[1], R_XY[1]],
                 'k--', alpha=0.3)
    L = 2.0
    for yaw, color, lab in [(yaw_face_t, 'g', 'face T'),
                             (yaw_face_r, 'b', 'face R'),
                             (middle_yaw_rad, 'm', 'middle')]:
        ax_geom.annotate('', xy=(P_XY[0] + L * np.cos(yaw), P_XY[1] + L * np.sin(yaw)),
                         xytext=P_XY,
                         arrowprops=dict(arrowstyle='->', color=color))
        ax_geom.text(P_XY[0] + (L + 0.3) * np.cos(yaw),
                     P_XY[1] + (L + 0.3) * np.sin(yaw), lab, color=color)
    ax_geom.set_xlim(0, 20)
    ax_geom.set_ylim(0, 20)
    ax_geom.set_xlabel('x [m]')
    ax_geom.set_ylabel('y [m]')
    ax_geom.set_title('Geometry (top-down)')
    ax_geom.legend()
    ax_geom.grid(alpha=0.3)

    ax_pow = fig.add_subplot(gs[1, 0])
    ax_pow.plot(yaws_deg, att_db, 'o-', color='C0',
                label=r'$|\sum GIH|^2$ with $\sqrt{\cos^3\theta}$ atten.')
    ax_pow.plot(yaws_deg, raw_db, 's--', color='C1', alpha=0.6,
                label=r'raw $|\sum GIH|^2$ (no atten.)')
    ax_pow.plot(yaws_deg, h_db, '^:', color='C2', alpha=0.6,
                label=r'$|\sum H|^2$ (T$\to$P, attenuated)')
    ax_pow.plot(yaws_deg, g_db, 'v:', color='C3', alpha=0.6,
                label=r'$|\sum G|^2$ (P$\to$R, attenuated)')
    ax_pow.axvline(a0, color='g', linestyle=':', alpha=0.5)
    ax_pow.axvline(a1, color='b', linestyle=':', alpha=0.5)
    ax_pow.axvline(middle_yaw_deg, color='m', linestyle=':', alpha=0.5)
    ax_pow.set_xlabel('RIS yaw [deg]')
    ax_pow.set_ylabel('power [dB]')
    ax_pow.set_title('Power at R vs RIS yaw')
    ax_pow.legend()
    ax_pow.grid(alpha=0.3)

    ax_cos = fig.add_subplot(gs[1, 1])
    c_in = np.clip(cos_in_arr, 0, 1)
    c_out = np.clip(cos_out_arr, 0, 1)
    # Plot in dB so the cube product (much smaller than the individual
    # cosines: ~ -24 dB when each cos ~ 0.4) stays visible alongside the
    # individual factors.
    eps = 1e-6
    ax_cos.plot(yaws_deg, 10 * np.log10(c_in + eps),
                label=r'$\cos\theta_{in}$ (T side)')
    ax_cos.plot(yaws_deg, 10 * np.log10(c_out + eps),
                label=r'$\cos\theta_{out}$ (R side)')
    ax_cos.plot(yaws_deg, 10 * np.log10(c_in ** 3 * c_out ** 3 + eps), 'k-',
                label=r'$\cos^3\theta_{in}\cos^3\theta_{out}$ (combined)')
    ax_cos.axvline(a0, color='g', linestyle=':', alpha=0.5, label='face T')
    ax_cos.axvline(a1, color='b', linestyle=':', alpha=0.5, label='face R')
    ax_cos.set_ylim(-60, 1)
    ax_cos.set_xlabel('RIS yaw [deg]')
    ax_cos.set_ylabel('factor [dB]')
    ax_cos.set_title('Angle-of-incidence factors (dB)')
    ax_cos.legend(fontsize=8)
    ax_cos.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(_ARGS.output, dpi=200, bbox_inches='tight')
    print(f'Saved {_ARGS.output}')
    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()

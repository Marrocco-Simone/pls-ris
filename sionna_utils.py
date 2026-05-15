import numpy as np
from typing import Tuple, List
from heatmap_situations import Point, Situation
from heatmap_utils import line_intersects_building

class Actor:
    """Represents a transmitter or receiver actor in the scene."""
    def __init__(self, name: str, position: Tuple[float, float, float],
                 orientation: Tuple[float, float, float], rows: int, cols: int):
        self.name = name
        self.position = position
        self.orientation = orientation
        self.rows = rows
        self.cols = cols

def calculate_orientation(from_point: Point, to_point: Point) -> Tuple[float, float, float]:
    """Yaw (α, radians) from one point toward another; ZYX intrinsic Euler (α,β,γ)."""
    vec = (to_point['x'] - from_point['x'], to_point['y'] - from_point['y'])
    yaw = float(np.arctan2(vec[1], vec[0]))
    return (yaw, 0.0, 0.0)

def calculate_ris_orientation(ris_point: Point, incident_point: Point,
                              reflected_points: List[Point]) -> Tuple[float, float, float]:
    """RIS yaw (α, radians) so its normal bisects incident and reflected directions."""
    vec_incident = (incident_point['x'] - ris_point['x'], incident_point['y'] - ris_point['y'])
    incident_angle = float(np.arctan2(vec_incident[1], vec_incident[0]))

    if len(reflected_points) == 0:
        return (incident_angle + np.pi / 2, 0.0, 0.0)

    reflected_angles = []
    for rp in reflected_points:
        vec = (rp['x'] - ris_point['x'], rp['y'] - ris_point['y'])
        reflected_angles.append(float(np.arctan2(vec[1], vec[0])))

    avg_reflected = sum(reflected_angles) / len(reflected_angles)
    incident_from_opposite = incident_angle + np.pi
    bisector = (incident_from_opposite + avg_reflected) / 2

    return (bisector - np.pi / 2, 0.0, 0.0)

def _first_visible_ris(point: Point, ris_points: List[Point], buildings) -> Point | None:
    for rp in ris_points:
        if not line_intersects_building(buildings, point, rp):
            return rp
    return ris_points[0] if ris_points else None


def create_tx_actor(transmitter: Point, ris_points: List[Point], receivers: List[Point], K: int, buildings=None) -> Actor:
    """Create transmitter actor with horizontal linear array (1×K)."""
    target = _first_visible_ris(transmitter, ris_points, buildings or [])
    if target is None:
        target = receivers[0]
    orientation = calculate_orientation(transmitter, target)
    return Actor(
        'T',
        (transmitter['x'], transmitter['y'], 1.5),
        orientation,
        rows=1,
        cols=K
    )

def create_ris_actor(name: str, ris_point: Point, orientation_rad: float, N: int) -> Actor:
    """Create RIS actor at the given yaw (radians) and array size."""
    return Actor(
        name,
        (ris_point['x'], ris_point['y'], 1.5),
        (float(orientation_rad), 0.0, 0.0),
        rows=int(np.sqrt(N)),
        cols=int(np.sqrt(N))
    )

def cos_incidence(ris_point: Point, other_point: Point, ris_yaw_rad: float) -> float:
    """cos(theta) between the RIS normal (yaw direction) and the line from the
    RIS to `other_point`. Negative when behind the panel."""
    dx = other_point['x'] - ris_point['x']
    dy = other_point['y'] - ris_point['y']
    d = np.hypot(dx, dy)
    if d == 0.0:
        return 0.0
    nx, ny = np.cos(ris_yaw_rad), np.sin(ris_yaw_rad)
    return float((dx * nx + dy * ny) / d)

def resolve_ris_yaw(situation: Situation, ris_index: int, ris_point: Point,
                    transmitter: Point, receivers: List[Point]) -> float:
    """Yaw (radians) for the i-th RIS in a situation.

    If `situation['ris_orientations']` is set, use that value (degrees → radians).
    Otherwise auto-compute via `calculate_ris_orientation`, filtering receivers
    visible from the RIS (no building between RIS and receiver).
    """
    manual_yaws = situation.get('ris_orientations')
    if manual_yaws is not None:
        return float(np.radians(manual_yaws[ris_index]))
    buildings = situation['buildings']
    visible = [r for r in receivers if not line_intersects_building(buildings, ris_point, r)]
    return calculate_ris_orientation(ris_point, transmitter, visible)[0]


def create_rx_actor(name: str, receiver: Point, ris_points: List[Point], transmitter: Point, K: int, buildings=None) -> Actor:
    """Create receiver actor with horizontal linear array (1×K)."""
    target = _first_visible_ris(receiver, ris_points, buildings or [])
    if target is None:
        target = transmitter
    orientation = calculate_orientation(receiver, target)
    return Actor(
        name,
        (receiver['x'], receiver['y'], 1.5),
        orientation,
        rows=1,
        cols=K
    )

from typing import List, TypedDict, Dict, Tuple, Any, Optional
from typing_extensions import NotRequired
from numpy import ndarray
import numpy as np

class Building(TypedDict):
    x: int
    y: int
    width: int
    height: int

class Point(TypedDict):
    x: float
    y: float

class ChannelMatrixView:
    """Helper class to enable channel_matrix[source][dest] syntax."""
    def __init__(self, parent: 'ChannelMatrix', source_key: Tuple[float, float]):
        self.parent = parent
        self.source_key = source_key

    def __getitem__(self, dest: Point) -> ndarray:
        dest_key = self.parent._point_to_key(dest)
        if self.source_key not in self.parent.data:
            raise KeyError(f"No channels from source {self.source_key}")
        if dest_key not in self.parent.data[self.source_key]:
            raise KeyError(f"No channel from {self.source_key} to {dest_key}")
        return self.parent.data[self.source_key][dest_key]

    def get(self, dest: Point, default=None) -> ndarray | None:
        dest_key = self.parent._point_to_key(dest)
        if self.source_key not in self.parent.data:
            return default
        return self.parent.data[self.source_key].get(dest_key, default)

class ChannelMatrix:
    """
    Channel matrix storage with dict-like access using Point dicts only.

    Usage:
        channel_matrix[point1][point2]  # Get channel from point1 to point2
        channel_matrix.get(point1, point2)  # Alternative access
        channel_matrix.set(point1, point2, H)  # Set channel
    """
    def __init__(self):
        self.data: Dict[Tuple[float, float], Dict[Tuple[float, float], ndarray]] = {}
        self.metadata: Dict[str, Any] = {}
        self.situation_name: str = ""

    def _point_to_key(self, point: Point) -> Tuple[float, float]:
        """Convert Point dict to hashable tuple key."""
        return (point['x'], point['y'])

    def _key_to_point(self, key: Tuple[float, float]) -> Point:
        """Convert tuple key back to Point dict."""
        return {'x': key[0], 'y': key[1]}

    def __getitem__(self, source: Point) -> ChannelMatrixView:
        """Support channel_matrix[source][dest] syntax."""
        source_key = self._point_to_key(source)
        return ChannelMatrixView(self, source_key)

    def get(self, source: Point, dest: Point, default=None) -> ndarray | None:
        """Get channel matrix from source to dest."""
        source_key = self._point_to_key(source)
        dest_key = self._point_to_key(dest)
        if source_key not in self.data:
            return default
        return self.data[source_key].get(dest_key, default)

    def set(self, source: Point, dest: Point, channel: ndarray):
        """Set channel matrix from source to dest."""
        source_key = self._point_to_key(source)
        dest_key = self._point_to_key(dest)
        if source_key not in self.data:
            self.data[source_key] = {}
        self.data[source_key][dest_key] = channel

    def has_channel(self, source: Point, dest: Point) -> bool:
        """Check if channel exists from source to dest."""
        source_key = self._point_to_key(source)
        dest_key = self._point_to_key(dest)
        return source_key in self.data and dest_key in self.data[source_key]

class Situation(TypedDict):
    simulation_name: str
    calculate: bool
    force_recompute: bool
    width: int
    height: int
    resolution: float
    buildings: List[Building]
    transmitter: Point
    ris_points: List[Point]
    receivers: List[Point]
    ris_orientations: NotRequired[Optional[List[float]]]

situations: List[Situation] = [
    {
        "simulation_name": "Single Reflection",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 12, 'height': 8},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 7,'y': 9}
        ],
        "receivers": [
            {'x': 16,'y': 11},
            {'x': 10,'y': 18}
        ],
    },
    {
        "simulation_name": "Single Reflection v2",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.05,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 1, 'height': 8},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 8,'y': 10}      
        ],
        "receivers": [
            {'x': 18,'y': 11},
            {'x': 14,'y': 5}
        ],
        "ris_orientations": [-45.0]
    },
        {
        "simulation_name": "Single Reflection v3",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.05,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 1, 'height': 8},
            {'x': 9, 'y': 0, 'width': 11, 'height': 4},
            {'x': 0, 'y': 0, 'width': 4, 'height': 10},
            {'x': 7, 'y': 16, 'width': 12, 'height': 4},
        ],
        "transmitter": {'x': 6,'y': 3},
        "ris_points": [
            {'x': 8,'y': 10}      
        ],
        "receivers": [
            {'x': 18,'y': 11},
            {'x': 14,'y': 5}
        ],
        "ris_orientations": [-45.0]
    },
    {
        "simulation_name": "RISs in series, only final",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 10, 'height': 10},
            {'x': 2, 'y': 4, 'width': 7, 'height': 1},
        ],
        "transmitter": {'x': 1, 'y': 1},
        "ris_points": [
            {'x': 0, 'y': 9}, 
            {'x': 10, 'y': 9}
        ],
        "receivers": [
            {'x': 16, 'y': 14}, 
            {'x': 12, 'y': 18}
        ]
    },
        {
        "simulation_name": "RISs in series, only final v2",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.05,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 10, 'height': 10},
            {'x': 10, 'y': 10, 'width': 4, 'height': 1},
            {'x': 10, 'y': 4, 'width': 10, 'height': 1},
        ],
        "transmitter": {'x': 1, 'y': 1},
        "ris_points": [
            {'x': 0, 'y': 9}, 
            {'x': 19, 'y': 5}
        ],
        "receivers": [
            {'x': 16, 'y': 14}, 
            {'x': 12, 'y': 18}
        ],
        "ris_orientations": [-30.0, 120.0]
    },
    {
        "simulation_name": "RISs in series",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 10, 'height': 10},
            {'x': 3, 'y': 4, 'width': 7, 'height': 1},
            {'x': 15, 'y': 10, 'width': 5, 'height': 1},
            {'x': 9, 'y': 0, 'width': 1, 'height': 8},
            {'x': 5, 'y': 7, 'width': 7, 'height': 1},
        ],
        "transmitter": {'x': 1, 'y': 1},
        "ris_points": [
            {'x': 0, 'y': 9},
            {'x': 10, 'y': 9},
            {'x': 18, 'y': 6},
        ],
        "receivers": [
            {'x': 4, 'y': 5},
            {'x': 14, 'y': 16},
            {'x': 12, 'y': 18},
            {'x': 11, 'y': 3},
            {'x': 15, 'y': 1},
        ]
    },
    {
        "simulation_name": "RISs in parallel",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            { 'x': 8, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 12, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 8, 'y': 11, 'width': 6, 'height': 1 },
            { 'x': 8, 'y': 15, 'width': 5, 'height': 5 },
        ],
        "transmitter": {'x': 10, 'y': 1},
        "ris_points": [
            {'x': 10, 'y': 10},
            {'x': 2, 'y': 2},
            {'x': 18, 'y': 18},
            {'x': 2, 'y': 18},
            {'x': 18, 'y': 3},
        ],
        "receivers": [
            {'x': 10, 'y': 12},
            {'x': 5, 'y': 13},
            {'x': 15, 'y': 7},
        ]
    },
        {
        "simulation_name": "RISs in parallel v2",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.05,
        "buildings": [
            { 'x': 8, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 12, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 8, 'y': 11, 'width': 6, 'height': 1 },
            { 'x': 8, 'y': 15, 'width': 5, 'height': 5 },
        ],
        "transmitter": {'x': 10, 'y': 1},
        "ris_points": [
            {'x': 10, 'y': 10},
            {'x': 2, 'y': 2},
            {'x': 18, 'y': 18},
            {'x': 2, 'y': 18},
            {'x': 18, 'y': 3},
        ],
        "receivers": [
            {'x': 10, 'y': 12},
            {'x': 5, 'y': 13},
            {'x': 15, 'y': 7},
        ],
        "ris_orientations": [-45.0, 60.0, -135.0, -45.0, 120.0]
    },
    {
        "simulation_name": "Single Reflection - More Resolution",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.05,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 12, 'height': 8},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 7,'y': 9}
        ],
        "receivers": [
            {'x': 16,'y': 11},
            {'x': 10,'y': 18}
        ],
        # todo remove
        "ris_orientations": [-30.0]
    },
    {
        "simulation_name": "Single Reflection - Rich Multipath",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            # Border walls (width/height 1, forming complete border)
            {'x': 0, 'y': 0, 'width': 20, 'height': 1},     # Bottom border
            {'x': 0, 'y': 19, 'width': 20, 'height': 1},    # Top border
            {'x': 0, 'y': 0, 'width': 1, 'height': 20},     # Left border
            {'x': 19, 'y': 0, 'width': 1, 'height': 20},    # Right border
            # Original buildings from Single Reflection
            {'x': 1, 'y': 10, 'width': 6, 'height': 9},
            {'x': 8, 'y': 1, 'width': 11, 'height': 7},
            # Additional interior buildings for rich multipath
            {'x': 10, 'y': 13, 'width': 2, 'height': 3},
            {'x': 14, 'y': 15, 'width': 3, 'height': 2},
            {'x': 5, 'y': 3, 'width': 1, 'height': 2},
            {'x': 16, 'y': 8, 'width': 2, 'height': 2},
            {'x': 2, 'y': 6, 'width': 1, 'height': 2},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 7,'y': 9}
        ],
        "receivers": [
            {'x': 16,'y': 11},
            {'x': 10,'y': 18}
        ]
    },
    {
        "simulation_name": "Single Reflection BIG",
        "calculate": False,
        "force_recompute": False,
        "width": 2000,
        "height": 2000,
        "resolution": 50,
        "buildings": [
            {'x': 0, 'y': 1000, 'width': 700, 'height': 1000},
            {'x': 800, 'y': 0, 'width': 1200, 'height': 800},
        ],
        "transmitter": {'x': 300, 'y': 300},
        "ris_points": [
            {'x': 700, 'y': 900}
        ],
        "receivers": [
            {'x': 1600, 'y': 1100},
            {'x': 1000, 'y': 1800}
        ]
    },
    {
        "simulation_name": "Single Reflection - Clustered Receivers",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 12, 'height': 8},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 7,'y': 9}
        ],
        "receivers": [
            {'x': 16,'y': 11},
            {'x': 14,'y': 11},
            {'x': 12,'y': 11}
        ]
    },
    {
        "simulation_name": "Single Reflection v2 small",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 1, 'height': 8},
        ],
        "transmitter": {'x': 3,'y': 3},
        "ris_points": [
            {'x': 8,'y': 10}
        ],
        "receivers": [
            {'x': 18,'y': 11},
            {'x': 14,'y': 5}
        ],
        "ris_orientations": [-45.0]
    },
    {
        "simulation_name": "Single Reflection v3 small",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 7, 'height': 10},
            {'x': 8, 'y': 0, 'width': 1, 'height': 8},
            {'x': 9, 'y': 0, 'width': 11, 'height': 4},
            {'x': 0, 'y': 0, 'width': 4, 'height': 10},
            {'x': 7, 'y': 16, 'width': 12, 'height': 4},
        ],
        "transmitter": {'x': 6,'y': 3},
        "ris_points": [
            {'x': 8,'y': 10}
        ],
        "receivers": [
            {'x': 18,'y': 11},
            {'x': 14,'y': 5}
        ],
        "ris_orientations": [-45.0]
    },
    {
        "simulation_name": "RISs in series, only final v2 small",
        "calculate": True,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            {'x': 0, 'y': 10, 'width': 10, 'height': 10},
            {'x': 10, 'y': 10, 'width': 4, 'height': 1},
            {'x': 10, 'y': 4, 'width': 10, 'height': 1},
        ],
        "transmitter": {'x': 1, 'y': 1},
        "ris_points": [
            {'x': 0, 'y': 9},
            {'x': 19, 'y': 5}
        ],
        "receivers": [
            {'x': 16, 'y': 14},
            {'x': 12, 'y': 18}
        ],
        "ris_orientations": [-30.0, 120.0]
    },
    {
        "simulation_name": "RISs in parallel v2 small",
        "calculate": False,
        "force_recompute": False,
        "width": 20,
        "height": 20,
        "resolution": 0.5,
        "buildings": [
            { 'x': 8, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 12, 'y': 0, 'width': 1, 'height': 7 },
            { 'x': 8, 'y': 11, 'width': 6, 'height': 1 },
            { 'x': 8, 'y': 15, 'width': 5, 'height': 5 },
        ],
        "transmitter": {'x': 10, 'y': 1},
        "ris_points": [
            {'x': 10, 'y': 10},
            {'x': 2, 'y': 2},
            {'x': 18, 'y': 18},
            {'x': 2, 'y': 18},
            {'x': 18, 'y': 3},
        ],
        "receivers": [
            {'x': 10, 'y': 12},
            {'x': 5, 'y': 13},
            {'x': 15, 'y': 7},
        ],
        "ris_orientations": [-45.0, 60.0, -135.0, -45.0, 120.0]
    },
]
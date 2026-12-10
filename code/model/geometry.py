"""
Geometry: medium at a point (medium) and distance to the next boundary (dist_to_boundary).

Frame centred on the target T, x towards the door, y towards the source, in cm.

medium(x, y): ordered list of zones (disks then rectangles), the first one containing
the point wins; otherwise killed zone (KILLED). The small zones (target, sphere, D, Cd...) are
therefore placed before the large ones, without having to define the large ones "with holes".

dist_to_boundary: ray r(t) = (x, y) + t (cos phi, sin phi), intersection with
  - the vertical lines     x = c :  t = (c - x) / ux
  - the horizontal lines   y = c :  t = (c - y) / uy
  - the circles of centre (cx, cy) and radius R: t^2 + 2 b t + (|r'|^2 - R^2) = 0,
    r' = r - (cx, cy), b = r'.u   (target, sphere and D)
and the smallest t > EPS is kept.
The lines are taken over their whole length: a line that does not separate
two media at that place gives a "false" boundary (M' = M), with no effect
on the result (memorylessness of the exponential), just one more loop iteration.
"""
# ============================ Geometric parameters (cm) ==============================
R_D_DEFAULT = 1.27   # default radius of detector D (examples, tools); the simulation uses R_D at the top of main.py
X_FE, TH_FE = 45.0, 10.0              # iron of the door: front face (cavity side) and thickness (back face at x = 55)
X_D, Y_D = 60.0, 0.0                  # centre of detector D
R_TARGET = 0.05     # W-186 target: disk of 1 mm diameter
R_INT = 1.25        # inner radius of the spheres (set4)
R_EXT_SET4 = (2.0, 4.5, 12.0, 14.5)   # outer radii of the spheres (set4)
X_MAX = 80.0        # right edge of the non-killed zone behind the door
EPS = 1e-8          # cm, so as not to find again the boundary the neutron is standing on
# ======================================================================================

import math
import numpy as np
from numba import njit

from model.nuclear_data import VOID, PE, BORATED_PE, CD, FE, W186, DET, KILLED


X_LINES = np.array([-50.0, -40.1, -40.0, -5.1, -5.0, 5.0, 5.1,
                    40.0, 40.1, 45.0, 50.0, 55.0, X_MAX])
Y_LINES = np.array([-50.0, -40.1, -40.0, -20.0, 20.0, 40.0, 40.1, 50.0])

# Rectangles (xmin, xmax, ymin, ymax, medium), tested in this order, after the disks
RECTANGLES = np.array([
    # Cd 1 mm, cavity side
    [-40.1, -40.0, -40.1, 40.1, CD],     # left wall
    [40.0, 40.1, -40.1, 40.1, CD],       # right wall (including in front of the door)
    [-40.1, 40.1, -40.1, -40.0, CD],     # bottom wall
    [5.0, 40.1, 40.0, 40.1, CD],         # top wall, right of the housing
    [-40.1, -5.0, 40.0, 40.1, CD],       # top wall, left of the housing
    [5.0, 5.1, 40.0, 50.0, CD],          # sides of the source housing
    [-5.1, -5.0, 40.0, 50.0, CD],
    # source housing, door
    [-5.0, 5.0, 40.0, 50.0, VOID],       # housing (S at (0, 45))
    [40.0, 45.0, -20.0, 20.0, BORATED_PE],  # door: borated PE
    [45.0, 55.0, -20.0, 20.0, FE],       # door: iron
    # large zones
    [-40.0, 40.0, -40.0, 40.0, VOID],    # cavity
    [-50.0, 50.0, -50.0, 50.0, BORATED_PE], # wall
    [50.0, X_MAX, -20.0, 20.0, VOID],    # non-killed zone behind the door
], dtype=np.float64)


def disks(R_ext=None, r_D=R_D_DEFAULT, no_target=False):
    """Disks (cx, cy, R, medium), tested before the rectangles; R_ext = None: no sphere.
    no_target = True (spectrum at the target position): target removed; void disk of radius R_INT at T (measurement
    zone of the spectrum; with a sphere, it is its inner cavity)."""
    L = [] if no_target else [[0.0, 0.0, R_TARGET, W186]]
    if R_ext is not None:
        L += [[0.0, 0.0, R_INT, VOID], [0.0, 0.0, R_ext, PE]]
    elif no_target:
        L += [[0.0, 0.0, R_INT, VOID]]
    L += [[X_D, Y_D, r_D, DET]]
    return np.array(L, dtype=np.float64)


def circles(R_ext=None, r_D=R_D_DEFAULT, no_target=False):
    """Boundary circles (cx, cy, R) = edges of the disks."""
    return disks(R_ext, r_D, no_target)[:, :3].copy()


@njit(cache=True)
def medium(x, y, disks, rectangles):
    """
    Medium at the point (x, y): first zone (disk then rectangle) containing the point.
    input  : (x, y) (cm), disks (cx, cy, R, M), rectangles (xmin, xmax, ymin, ymax, M)
    output : M (medium number, KILLED outside all zones)
    """
    for i in range(disks.shape[0]):
        dx = x - disks[i, 0]
        dy = y - disks[i, 1]
        if dx * dx + dy * dy < disks[i, 2] * disks[i, 2]:
            return int(disks[i, 3])
    for i in range(rectangles.shape[0]):
        if rectangles[i, 0] < x < rectangles[i, 1] and rectangles[i, 2] < y < rectangles[i, 3]:
            return int(rectangles[i, 4])
    return KILLED


@njit(cache=True)
def dist_to_boundary(x, y, phi, x_lines, y_lines, circles):
    """
    Distance to the next boundary along the direction phi.
    input  : (x, y) position (cm), phi direction (rad), x_lines, y_lines, circles (cx, cy, R)
    output : d (cm)
    """
    ux = math.cos(phi)
    uy = math.sin(phi)
    d = np.inf
    for c in x_lines:
        if ux != 0.0:
            t = (c - x) / ux
            if EPS < t < d:
                d = t
    for c in y_lines:
        if uy != 0.0:
            t = (c - y) / uy
            if EPS < t < d:
                d = t
    for i in range(circles.shape[0]):
        x_rel = x - circles[i, 0]
        y_rel = y - circles[i, 1]
        R = circles[i, 2]
        b = x_rel * ux + y_rel * uy
        Delta = b * b - (x_rel * x_rel + y_rel * y_rel - R * R)
        if Delta >= 0.0:
            sqrt_Delta = math.sqrt(Delta)
            t = -b - sqrt_Delta
            if EPS < t < d:
                d = t
            t = -b + sqrt_Delta
            if EPS < t < d:
                d = t
    return d

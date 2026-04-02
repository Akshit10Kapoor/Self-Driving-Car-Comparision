"""
track.py — Builds the navigable pixel grid from the track-border image.
Call build_grid(track_border_surf) once at startup.
All pathfinding algorithms import WALKABLE, GW, GH, STEP from here.
"""
import time
import collections
import pygame
import numpy as np

# Grid resolution: every STEP pixels = 1 grid cell
STEP = 4

# These are populated by build_grid()
GW: int = 0
GH: int = 0
WALKABLE: np.ndarray = None   # shape (GH, GW), dtype bool
_BORDER_SURF = None


def build_grid(track_border_surf: pygame.Surface) -> None:
    """
    Scan the track border surface to determine which grid cells are walkable.
    Must be called once after pygame assets are loaded.
    """
    global GW, GH, WALKABLE, _BORDER_SURF
    _BORDER_SURF = track_border_surf

    w, h = track_border_surf.get_size()
    GW = w // STEP
    GH = h // STEP

    print(f"[track] Building {GW}×{GH} grid (STEP={STEP})…", end=" ", flush=True)
    t0 = time.perf_counter()

    arr = pygame.surfarray.array_alpha(track_border_surf)   # shape (w, h)
    WALKABLE = np.ones((GH, GW), dtype=bool)

    for gx in range(GW):
        for gy in range(GH):
            px, py = gx * STEP, gy * STEP
            if px < w and py < h:
                if arr[px, py] > 30:          # border pixel → wall
                    WALKABLE[gy, gx] = False

    del arr
    print(f"done  ({(time.perf_counter()-t0)*1000:.0f} ms)")


# ── Coordinate helpers ────────────────────────────────────────────────────────

def world_to_grid(wx: float, wy: float):
    return int(wx // STEP), int(wy // STEP)


def grid_to_world(gx: int, gy: int):
    return gx * STEP + STEP // 2, gy * STEP + STEP // 2


def is_walkable(gx: int, gy: int) -> bool:
    return 0 <= gx < GW and 0 <= gy < GH and WALKABLE[gy, gx]


def nearest_walkable(gx: int, gy: int):
    """BFS to snap an off-track grid cell to the nearest walkable one."""
    if is_walkable(gx, gy):
        return gx, gy
    q = collections.deque([(gx, gy)])
    seen = {(gx, gy)}
    while q:
        cx, cy = q.popleft()
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (cx+dx, cy+dy)
            if nb not in seen and 0 <= nb[0] < GW and 0 <= nb[1] < GH:
                seen.add(nb)
                if is_walkable(*nb):
                    return nb
                q.append(nb)
    return gx, gy


# ── Neighbour directions (8-connected) ───────────────────────────────────────
DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
COST8 = {(dx,dy): (1.414 if dx != 0 and dy != 0 else 1.0) for dx,dy in DIRS8}
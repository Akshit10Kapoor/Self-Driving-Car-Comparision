"""
pathfinding_algos.py — Pure pathfinding functions.

All four algorithms share the same signature:

    search(start_world, goal_world) -> (path_world, nodes_explored, elapsed_ms)

Where:
    start_world / goal_world : (x, y) in pixel space
    path_world               : list of (x, y) pixel waypoints (may be empty)
    nodes_explored           : int
    elapsed_ms               : float

They all use the grid built in track.py.
"""
import math
import heapq
import time
import collections

from track import (
    world_to_grid, grid_to_world, is_walkable, nearest_walkable,
    DIRS8, COST8,
)


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _heuristic(a, b) -> float:
    """Euclidean distance heuristic (admissible for 8-connected grid)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _reconstruct(came_from: dict, current) -> list:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _snap(world_pos):
    """World → grid, snapping off-track starts/goals to nearest walkable."""
    gx, gy = world_to_grid(*world_pos)
    return nearest_walkable(gx, gy)


def _to_world(grid_path: list) -> list:
    return [grid_to_world(gx, gy) for gx, gy in grid_path]


# ══════════════════════════════════════════════════════════════════════════════
#  1. A*  (heuristic + cost — optimal and fast)
# ══════════════════════════════════════════════════════════════════════════════

def astar(start_world, goal_world):
    """
    A* Search.
    Uses Euclidean heuristic on an 8-connected grid.
    Optimal and typically much faster than Dijkstra on open maps.
    """
    start = _snap(start_world)
    goal  = _snap(goal_world)

    t0 = time.perf_counter()
    # (f_score, g_score, node)
    open_heap = [(0 + _heuristic(start, goal), 0.0, start)]
    came_from: dict = {}
    g_score   = {start: 0.0}
    explored  = 0

    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        explored += 1

        if curr == goal:
            path = _reconstruct(came_from, curr)
            return _to_world(path), explored, (time.perf_counter() - t0) * 1000

        if g > g_score.get(curr, float("inf")):
            continue   # stale entry

        for dx, dy in DIRS8:
            nb    = (curr[0] + dx, curr[1] + dy)
            if not is_walkable(*nb):
                continue
            new_g = g_score[curr] + COST8[(dx, dy)]
            if new_g < g_score.get(nb, float("inf")):
                g_score[nb]  = new_g
                came_from[nb] = curr
                heapq.heappush(open_heap,
                               (new_g + _heuristic(nb, goal), new_g, nb))

    return [], explored, (time.perf_counter() - t0) * 1000


# ══════════════════════════════════════════════════════════════════════════════
#  2. Dijkstra  (cost only — optimal, explores more nodes than A*)
# ══════════════════════════════════════════════════════════════════════════════

def dijkstra(start_world, goal_world):
    """
    Dijkstra's Algorithm (Uniform-Cost Search).
    Explores by cumulative cost only; no heuristic.
    Optimal but expands far more nodes than A* in large open spaces.
    """
    start = _snap(start_world)
    goal  = _snap(goal_world)

    t0       = time.perf_counter()
    open_heap = [(0.0, start)]
    came_from: dict = {}
    dist      = {start: 0.0}
    explored  = 0

    while open_heap:
        d, curr = heapq.heappop(open_heap)
        explored += 1

        if curr == goal:
            path = _reconstruct(came_from, curr)
            return _to_world(path), explored, (time.perf_counter() - t0) * 1000

        if d > dist.get(curr, float("inf")):
            continue

        for dx, dy in DIRS8:
            nb    = (curr[0] + dx, curr[1] + dy)
            if not is_walkable(*nb):
                continue
            new_d = dist[curr] + COST8[(dx, dy)]
            if new_d < dist.get(nb, float("inf")):
                dist[nb]      = new_d
                came_from[nb] = curr
                heapq.heappush(open_heap, (new_d, nb))

    return [], explored, (time.perf_counter() - t0) * 1000


# ══════════════════════════════════════════════════════════════════════════════
#  3. BFS  (breadth-first — optimal for unweighted graph)
# ══════════════════════════════════════════════════════════════════════════════

def bfs(start_world, goal_world):
    """
    Breadth-First Search.
    Guarantees shortest path in an unweighted (all edges = 1) graph.
    Typically explores more nodes than A* but less than Dijkstra on weighted.
    """
    start = _snap(start_world)
    goal  = _snap(goal_world)

    t0        = time.perf_counter()
    queue     = collections.deque([start])
    came_from = {start: None}
    explored  = 0

    while queue:
        curr = queue.popleft()
        explored += 1

        if curr == goal:
            # Reconstruct manually (came_from[start] = None sentinel)
            path, node = [], goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return _to_world(path), explored, (time.perf_counter() - t0) * 1000

        for dx, dy in DIRS8:
            nb = (curr[0] + dx, curr[1] + dy)
            if is_walkable(*nb) and nb not in came_from:
                came_from[nb] = curr
                queue.append(nb)

    return [], explored, (time.perf_counter() - t0) * 1000


# ══════════════════════════════════════════════════════════════════════════════
#  4. Greedy Best-First  (heuristic only — fast, NOT always optimal)
# ══════════════════════════════════════════════════════════════════════════════

def greedy(start_world, goal_world):
    """
    Greedy Best-First Search.
    Always expands the node that LOOKS closest to the goal (heuristic only).
    Very fast in open space but can take suboptimal or even very long paths
    when walls force detours.
    """
    start = _snap(start_world)
    goal  = _snap(goal_world)

    t0        = time.perf_counter()
    open_heap = [(_heuristic(start, goal), start)]
    came_from: dict = {}
    visited   = {start}
    explored  = 0

    while open_heap:
        _, curr = heapq.heappop(open_heap)
        explored += 1

        if curr == goal:
            path = _reconstruct(came_from, curr)
            return _to_world(path), explored, (time.perf_counter() - t0) * 1000

        for dx, dy in DIRS8:
            nb = (curr[0] + dx, curr[1] + dy)
            if is_walkable(*nb) and nb not in visited:
                visited.add(nb)
                came_from[nb] = curr
                heapq.heappush(open_heap, (_heuristic(nb, goal), nb))

    return [], explored, (time.perf_counter() - t0) * 1000


# ── Registry ───────────────────────────────────────────────────────────────────
ALGO_FUNCTIONS = {
    "A*":      astar,
    "Dijkstra": dijkstra,
    "BFS":     bfs,
    "Greedy":  greedy,
}
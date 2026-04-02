
"""
pathfinding_car.py — A single car that navigates by following a precomputed
waypoint path.  Used by all four pathfinding algorithm runners.
"""
import math
import pygame

from utils     import blit_rotate_center
from constants import (
    COINS, NUM_CHECKPOINTS, CAR_START_POS,
    CAR_MAX_VEL, CAR_ROT_VEL, CAR_ACCEL,
    SENSOR_COUNT, SENSOR_MAX, CHECKPOINT_RADIUS,
    SENSOR_CLR,
)
from track     import STEP
from stats     import Stats
from pathfinding_algos import ALGO_FUNCTIONS


# ── Waypoint smoothing ──────────────────────────────────────────────────────────

def smooth_path(path: list, skip: int = 5) -> list:
    """Keep every Nth waypoint to reduce micro-jitter while navigating."""
    if len(path) <= 2:
        return path
    return [path[0]] + path[1:-1:skip] + [path[-1]]


# ══════════════════════════════════════════════════════════════════════════════

class PathfindingCar:
    """
    A car that:
      1. Calls the chosen pathfinding algorithm to find a path to the
         next checkpoint.
      2. Steers toward the waypoints using a simple proportional controller.
      3. Reports all timing / node stats into a Stats object.
    """

    def __init__(self, algo_name: str,
                 red_surf: pygame.Surface,
                 green_surf: pygame.Surface,
                 track_border_surf: pygame.Surface,
                 track_border_mask: pygame.Mask,
                 stats: Stats):

        self.algo_name  = algo_name
        self._search_fn = ALGO_FUNCTIONS[algo_name]
        self._red       = red_surf
        self._green     = green_surf
        self._tbsurf    = track_border_surf
        self._tbmask    = track_border_mask
        self.stats      = stats

        self._reset_state()

    # ── State ─────────────────────────────────────────────────────────────────

    def _reset_state(self):
        self.img    = self._red
        self.x, self.y = CAR_START_POS
        self.vel    = 0.0
        self.angle  = 0.0
        self.damage = False

        self.checkpoint_idx  = 0   # index into COINS
        self.checkpoints_hit = 0
        self.laps            = 0

        self._path      : list = []   # current waypoint list (world coords)
        self._wp_idx    : int  = 0    # index of current target waypoint
        self._sensor_d  = [1.0] * SENSOR_COUNT

    def reset(self):
        self._reset_state()
        self.stats.reset()

    # ── Draw helpers ──────────────────────────────────────────────────────────

    def draw(self, win: pygame.Surface):
        blit_rotate_center(win, self.img, (self.x, self.y), self.angle)

    def draw_sensors(self, win: pygame.Surface):
        cx = int(self.x + self.img.get_width()  / 2)
        cy = int(self.y + self.img.get_height() / 2)
        for i, d in enumerate(self._sensor_d):
            theta = math.radians(self.angle) + i * (math.pi / (SENSOR_COUNT - 1))
            length = int(d * SENSOR_MAX)
            ex = int(cx + length * math.cos(theta))
            ey = int(cy - length * math.sin(theta))
            pygame.draw.line(win, SENSOR_CLR, (cx, cy), (ex, ey), 1)

    def draw_path(self, win: pygame.Surface, color):
        """Draw the planned path: dim for past, bright for ahead."""
        if len(self._path) < 2:
            return
        pts = [(int(x), int(y)) for x, y in self._path]
        # Full path (faint)
        pygame.draw.lines(win, (*color[:3], 60), False, pts, 1)
        # Remaining ahead (bright)
        ahead = pts[self._wp_idx : self._wp_idx + 60]
        if len(ahead) > 1:
            pygame.draw.lines(win, (*color[:3], 200), False, ahead, 2)

    # ── Sensors ───────────────────────────────────────────────────────────────

    def _update_sensors(self):
        cx = int(self.x + self.img.get_width()  / 2)
        cy = int(self.y + self.img.get_height() / 2)
        w, h = self._tbsurf.get_size()
        for i in range(SENSOR_COUNT):
            theta = math.radians(self.angle) + i * (math.pi / (SENSOR_COUNT - 1))
            for d in range(1, SENSOR_MAX + 1):
                fx = int(cx + d * math.cos(theta))
                fy = int(cy - d * math.sin(theta))
                if not (0 <= fx < w and 0 <= fy < h):
                    self._sensor_d[i] = d / SENSOR_MAX; break
                try:
                    if self._tbsurf.get_at((fx, fy))[3] > 30:
                        self._sensor_d[i] = d / SENSOR_MAX; break
                except Exception:
                    self._sensor_d[i] = d / SENSOR_MAX; break
            else:
                self._sensor_d[i] = 1.0

    # ── Pathfinding ───────────────────────────────────────────────────────────

    def _plan_path(self):
        """Run the search algorithm to the current checkpoint."""
        goal = (int(COINS[self.checkpoint_idx][0]),
                int(COINS[self.checkpoint_idx][1]))
        start = (int(self.x), int(self.y))

        raw_path, nodes, ms = self._search_fn(start, goal)
        smooth = smooth_path(raw_path, skip=5) if raw_path else []

        self._path   = smooth
        self._wp_idx = 0

        self.stats.record_segment(nodes, ms, len(raw_path))

    # ── Steering ──────────────────────────────────────────────────────────────

    def _steer(self):
        if self._wp_idx >= len(self._path):
            return

        tx, ty = self._path[self._wp_idx]
        cx = self.x + self.img.get_width()  / 2
        cy = self.y + self.img.get_height() / 2

        dx, dy = tx - cx, ty - cy
        dist   = math.hypot(dx, dy)

        if dist < STEP * 2:
            self._wp_idx += 1
            return

        target_angle = math.degrees(math.atan2(-dx, -dy))
        diff = (target_angle - self.angle + 360) % 360
        if diff > 180:
            diff -= 360

        turn = min(CAR_ROT_VEL, abs(diff)) * (1 if diff > 0 else -1)
        self.angle += turn

        speed_factor = max(0.4, 1.0 - abs(diff) / 90.0)
        target_vel   = CAR_MAX_VEL * speed_factor

        if self.vel < target_vel:
            self.vel = min(self.vel + CAR_ACCEL, target_vel)
        else:
            self.vel = max(self.vel - CAR_ACCEL, target_vel * 0.5)

        rad = math.radians(self.angle)
        self.y -= math.cos(rad) * self.vel
        self.x -= math.sin(rad) * self.vel

    # ── Collision & checkpoints ───────────────────────────────────────────────

    def _check_collision(self):
        car_mask = pygame.mask.from_surface(self.img)
        offset   = (int(self.x), int(self.y))
        if self._tbmask.overlap(car_mask, offset) is not None:
            self.damage = True
            self.img    = self._green
            self.vel    = 0
            self.stats.crashed = True

    def _check_checkpoint(self) -> bool:
        cx, cy = COINS[self.checkpoint_idx]
        car_cx = self.x + self.img.get_width()  / 2
        car_cy = self.y + self.img.get_height() / 2
        if math.hypot(car_cx - cx, car_cy - cy) < CHECKPOINT_RADIUS:
            self.checkpoints_hit    += 1
            self.stats.checkpoints_reached += 1
            self.checkpoint_idx = (self.checkpoint_idx + 1) % NUM_CHECKPOINTS
            if self.checkpoint_idx == 0:
                self.laps += 1
                self.stats.laps_completed += 1
            self._path = []   # force re-plan
            return True
        return False

    # ── Main update ───────────────────────────────────────────────────────────

    def update(self):
        """Call once per frame. Updates sensors, plans path if needed, steers."""
        if self.damage:
            return

        self._update_sensors()

        if not self._path or self._wp_idx >= len(self._path):
            self._plan_path()

        self._steer()
        self._check_collision()
        self._check_checkpoint()
        self.stats.tick()
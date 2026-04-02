"""
neural_net.py — Original Neural Network + Genetic Algorithm runner.
Refactored for clean integration with the comparison framework.

Public API
----------
NeuralNetRunner
    .update(win, images) → bool   (True = generation ended)
    .stats                → Stats
    .reset()
"""
import math
import time
import copy
import random
import numpy as np
import pygame

from utils     import blit_rotate_center
from constants import (
    COINS, NUM_CHECKPOINTS, CAR_START_POS, FINISH_POSITION,
    CAR_MAX_VEL, CAR_ROT_VEL, CAR_ACCEL,
    SENSOR_COUNT, SENSOR_MAX, CHECKPOINT_RADIUS,
    ALGO_NEURAL, ALGO_COLORS, SENSOR_CLR,
)
from stats import Stats

# ── Assets (imported by runner, not loaded here) ──────────────────────────────
# Caller passes RED_CAR, GREEN_CAR, TRACK_BORDER_MASK, FINISH_MASK surfaces.


# ══════════════════════════════════════════════════════════════════════════════
#  Neural network internals (unchanged logic from original)
# ══════════════════════════════════════════════════════════════════════════════

class Layer:
    def __init__(self, input_count: int, output_count: int):
        self.inputs  = np.zeros(input_count)
        self.outputs = np.zeros(output_count)
        self.biases  = np.random.rand(output_count) * 2 - 1
        self.weights = np.random.rand(input_count, output_count) * 2 - 1

    def feed_forward(self, given_inputs):
        self.inputs = np.array(given_inputs)
        weighted_sum = self.inputs @ self.weights           # (output_count,)
        self.outputs = (weighted_sum > self.biases).astype(float)
        return self.outputs


class NeuralNetwork:
    def __init__(self, neuron_counts):
        self.layers = [
            Layer(neuron_counts[i], neuron_counts[i + 1])
            for i in range(len(neuron_counts) - 1)
        ]

    def feed_forward(self, given_inputs):
        out = self.layers[0].feed_forward(given_inputs)
        for layer in self.layers[1:]:
            out = layer.feed_forward(out)
        return out

    def mutate(self, amount: float = 0.1):
        for layer in self.layers:
            for i in range(layer.biases.shape[0]):
                layer.biases[i] = np.interp(
                    amount, [-1, 1], [layer.biases[i], random.random() * 2 - 1]
                )
            for i in range(layer.weights.shape[0]):
                for j in range(layer.weights.shape[1]):
                    layer.weights[i, j] = np.interp(
                        amount, [-1, 1],
                        [layer.weights[i, j], random.random() * 2 - 1]
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  Single AI car
# ══════════════════════════════════════════════════════════════════════════════

class AICar:
    def __init__(self, red_car_surf, green_car_surf, track_border_surf):
        self._red   = red_car_surf
        self._green = green_car_surf
        self._track = track_border_surf

        self.img    = self._red
        self.x, self.y = CAR_START_POS
        self.vel    = 0.0
        self.angle  = 0.0
        self.damage = False

        self.dis          = np.zeros(SENSOR_COUNT)
        self.brain        = NeuralNetwork([SENSOR_COUNT, 6, 4])
        self.points       = 0
        self.points_pos   = 0
        self.time_last_cp = time.perf_counter()

    # ── Drawing ──────────────────────────────────────────────────────────────
    def draw(self, win):
        blit_rotate_center(win, self.img, (self.x, self.y), self.angle)

    def draw_sensors(self, win):
        sx = int(self.x + self.img.get_width()  / 2)
        sy = int(self.y + self.img.get_height() / 2)
        for i in range(SENSOR_COUNT):
            theta = math.radians(self.angle) + i * (math.pi / (SENSOR_COUNT - 1))
            length = int(self.dis[i] * SENSOR_MAX)
            ex = int(sx + length * math.cos(theta))
            ey = int(sy - length * math.sin(theta))
            pygame.draw.line(win, SENSOR_CLR, (sx, sy), (ex, ey), 1)

    # ── Physics ──────────────────────────────────────────────────────────────
    def _move(self):
        rad = math.radians(self.angle)
        self.y -= math.cos(rad) * self.vel
        self.x -= math.sin(rad) * self.vel

    def rotate(self, left=False, right=False):
        if left:  self.angle += CAR_ROT_VEL
        if right: self.angle -= CAR_ROT_VEL

    def move_forward(self):
        self.vel = min(self.vel + CAR_ACCEL, CAR_MAX_VEL)
        self._move()

    def move_backward(self):
        self.vel = max(self.vel - CAR_ACCEL, -CAR_MAX_VEL / 2)
        self._move()

    def reduce_speed(self):
        self.vel = max(self.vel - CAR_ACCEL / 2, 0)
        self._move()

    # ── Sensors ──────────────────────────────────────────────────────────────
    def update_sensors(self):
        sx = int(self.x + self.img.get_width()  / 2)
        sy = int(self.y + self.img.get_height() / 2)
        w, h = self._track.get_size()

        for i in range(SENSOR_COUNT):
            theta = math.radians(self.angle) + i * (math.pi / (SENSOR_COUNT - 1))
            length = 0
            while True:
                fx = int(sx + length * math.cos(theta))
                fy = int(sy - length * math.sin(theta))
                if not (0 <= fx < w and 0 <= fy < h):
                    break
                if self._track.get_at((fx, fy))[3] > 0:   # border hit
                    break
                length += 1
                if length >= SENSOR_MAX:
                    break
            self.dis[i] = min(length, SENSOR_MAX) / SENSOR_MAX

    # ── Collision ─────────────────────────────────────────────────────────────
    def collide(self, mask, x=0, y=0):
        car_mask = pygame.mask.from_surface(self.img)
        return mask.overlap(car_mask, (int(self.x - x), int(self.y - y)))

    def handle_collision(self, track_border_mask):
        if self.collide(track_border_mask) is not None:
            self.damage = True
            self.img    = self._green

    # ── Checkpoint ───────────────────────────────────────────────────────────
    def get_points(self):
        cx, cy = COINS[self.points_pos]
        d = math.hypot(self.x - cx, self.y - cy)
        if d < CHECKPOINT_RADIUS:
            self.points     += 1
            self.points_pos  = (self.points_pos + 1) % NUM_CHECKPOINTS
            self.time_last_cp = time.perf_counter()

    def timeout(self, limit: float = 5.0):
        if time.perf_counter() - self.time_last_cp > limit:
            self.damage = True
            self.img    = self._green

    # ── Brain ─────────────────────────────────────────────────────────────────
    def think(self):
        return self.brain.feed_forward(self.dis)

    def apply_output(self, output):
        moved = False
        if output[0]: self.rotate(left=True)
        if output[1]: self.rotate(right=True)
        if output[2]: self.move_forward();  moved = True
        if output[3]: self.move_backward(); moved = True
        if not moved: self.reduce_speed()

    def update_brain(self, new_brain: NeuralNetwork):
        self.brain = copy.deepcopy(new_brain)

    def restart(self):
        self.img      = self._red
        self.x, self.y = CAR_START_POS
        self.vel      = 0.0
        self.angle    = 0.0
        self.damage   = False
        self.points   = 0
        self.points_pos = 0
        self.time_last_cp = time.perf_counter()


# ══════════════════════════════════════════════════════════════════════════════
#  Neural Net Runner  (genetic algorithm loop)
# ══════════════════════════════════════════════════════════════════════════════

class NeuralNetRunner:
    """
    Manages a population of AICars trained with a genetic algorithm.

    update(win, images) → draws everything and returns True when a
    generation ends (caller bumps the generation counter).
    """
    POPULATION = 100
    MUTATION   = 0.10

    def __init__(self, red_surf, green_surf, track_border_surf,
                 track_border_mask, finish_mask):
        self._red    = red_surf
        self._green  = green_surf
        self._tbsurf = track_border_surf
        self._tbmask = track_border_mask
        self._fmask  = finish_mask

        self.stats      = Stats(algo_name=ALGO_NEURAL)
        self.generation = 1
        self._epoch_t   = time.perf_counter()
        self._cars: list[AICar] = []
        self._spawn_population()

    # ── Public API ────────────────────────────────────────────────────────────
    def reset(self):
        self.stats      = Stats(algo_name=ALGO_NEURAL)
        self.generation = 1
        self._epoch_t   = time.perf_counter()
        self._spawn_population()

    def update(self, win, images) -> bool:
        """Draw + update all cars. Returns True if this generation is done."""
        # Draw world
        for img, pos in images:
            win.blit(img, pos)

        # Draw & update each car
        for car in self._cars:
            car.draw(win)
            if not car.damage:
                car.draw_sensors(win)
                car.update_sensors()
                car.get_points()
                car.timeout()
                car.handle_collision(self._tbmask)
                car.apply_output(car.think())

        # Tick stats
        self.stats.tick()

        # Check finish
        best_car = max(self._cars, key=lambda c: c.points)
        alive    = [c for c in self._cars if not c.damage]

        generation_done = (len(alive) == 0)
        if generation_done:
            self._end_generation(best_car)
            return True

        return False

    def get_hud_data(self) -> dict:
        best = max(self._cars, key=lambda c: c.points)
        alive = sum(1 for c in self._cars if not c.damage)
        return {
            "generation": self.generation,
            "alive":      alive,
            "best_score": best.points,
            "epoch_time": time.perf_counter() - self._epoch_t,
        }

    # ── Internals ─────────────────────────────────────────────────────────────
    def _spawn_population(self):
        self._cars = [
            AICar(self._red, self._green, self._tbsurf)
            for _ in range(self.POPULATION)
        ]

    def _end_generation(self, best_car: AICar):
        best_pts = best_car.points
        avg_pts  = sum(c.points for c in self._cars) / self.POPULATION

        self.stats.record_generation(best_pts, avg_pts)
        self.stats.checkpoints_reached = max(
            self.stats.checkpoints_reached, best_pts
        )
        print(
            f"[Neural] Gen {self.generation:>3}  "
            f"best={best_pts}  avg={avg_pts:.1f}  "
            f"time={time.perf_counter()-self._epoch_t:.1f}s"
        )

        # Genetic step: copy best → all, mutate
        for i, car in enumerate(self._cars):
            car.update_brain(best_car.brain)
            if i != 0:
                car.brain.mutate(self.MUTATION)
            car.restart()

        self.generation += 1
        self._epoch_t = time.perf_counter()
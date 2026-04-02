"""
dashboard.py — Live comparison dashboard.

Renders a matplotlib figure (updated in a separate thread) showing
real-time metrics for all 5 algorithm runs side by side.

Usage:
    dash = Dashboard(stats_dict)   # stats_dict: {algo_name: Stats}
    dash.start()                   # starts background refresh thread
    dash.stop()                    # call on quit
"""
import threading
import time
import math
from typing import Dict

import matplotlib
matplotlib.use("Agg")           # off-screen render; no separate GUI window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pygame

from constants import ALL_ALGOS, ALGO_COLORS, ALGO_NEURAL
from stats     import Stats


# Convert 0-255 RGB to 0-1 float for matplotlib
def _c(rgb):
    return tuple(v / 255 for v in rgb)


# ══════════════════════════════════════════════════════════════════════════════

class Dashboard:
    """
    Maintains a matplotlib figure and periodically redraws it into a
    pygame surface that the main loop blits onto the screen.

    Four panels:
      A  Checkpoints over time
      B  Nodes explored per segment  (pathfinding) / gen (neural)
      C  Search time ms per segment
      D  Comparison bar chart (best checkpoints per algo)
    """

    FIG_W_PX = 900
    FIG_H_PX = 520
    REFRESH_S = 0.5   # redraw interval

    def __init__(self, stats_dict: Dict[str, Stats]):
        self._stats = stats_dict
        self._lock  = threading.Lock()
        self._surf  : pygame.Surface | None = None
        self._dirty = True
        self._running = False
        self._thread  = None

        # Pre-create figure
        dpi = 96
        self._fig, self._axes = plt.subplots(
            2, 2,
            figsize=(self.FIG_W_PX / dpi, self.FIG_H_PX / dpi),
            dpi=dpi,
        )
        self._fig.patch.set_facecolor("#0c0c16")
        for ax in self._axes.flat:
            ax.set_facecolor("#12121e")
            ax.tick_params(colors="#aaaaaa", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")
        self._fig.tight_layout(pad=2.0)

    # ── Threading ─────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            self._redraw()
            time.sleep(self.REFRESH_S)

    # ── Surface access ────────────────────────────────────────────────────────

    def get_surface(self) -> pygame.Surface | None:
        """Return the latest rendered pygame surface (may be None initially)."""
        with self._lock:
            return self._surf

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _redraw(self):
        with self._lock:
            stats = {k: v for k, v in self._stats.items()}   # shallow copy refs

        axes = self._axes
        ax_cp, ax_nodes, ax_ms, ax_bar = (
            axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        )

        for ax in self._axes.flat:
            ax.cla()
            ax.set_facecolor("#12121e")
            ax.tick_params(colors="#aaaaaa", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")

        # ── Panel A: Checkpoints over time ────────────────────────────────────
        ax_cp.set_title("Checkpoints Reached Over Time", color="#aaaacc", fontsize=9)
        ax_cp.set_xlabel("Segment / Generation", color="#888899", fontsize=7)
        ax_cp.set_ylabel("Cumulative Checkpoints", color="#888899", fontsize=7)

        for name in ALL_ALGOS:
            s = stats.get(name)
            if s is None:
                continue
            color = _c(ALGO_COLORS[name])

            if name == ALGO_NEURAL:
                if s.gen_best:
                    xs = list(range(1, len(s.gen_best) + 1))
                    ax_cp.plot(xs, s.gen_best, color=color,
                               linewidth=1.8, label=f"{name} (best/gen)", marker="o",
                               markersize=3)
                    ax_cp.plot(xs, s.gen_avg, color=color,
                               linewidth=1.0, linestyle="--",
                               label=f"{name} (avg/gen)", alpha=0.6)
            else:
                if s.seg_nodes:
                    # Cumulative checkpoints (1 per segment)
                    xs  = list(range(1, s.segments_done + 1))
                    cps = list(range(1, s.segments_done + 1))
                    ax_cp.plot(xs, cps, color=color, linewidth=1.8,
                               label=name, marker="s", markersize=3)

        ax_cp.legend(fontsize=6, facecolor="#1a1a2e", labelcolor="white",
                     loc="upper left")
        ax_cp.grid(True, alpha=0.15, color="#333355")

        # ── Panel B: Nodes Explored per Segment ───────────────────────────────
        ax_nodes.set_title("Nodes Explored per Segment", color="#aaaacc", fontsize=9)
        ax_nodes.set_xlabel("Segment", color="#888899", fontsize=7)
        ax_nodes.set_ylabel("Nodes", color="#888899", fontsize=7)

        for name in ALL_ALGOS:
            s = stats.get(name)
            if s is None or name == ALGO_NEURAL:
                continue
            color = _c(ALGO_COLORS[name])
            if s.seg_nodes:
                xs = list(range(1, len(s.seg_nodes) + 1))
                ax_nodes.plot(xs, s.seg_nodes, color=color,
                              linewidth=1.5, label=name, marker="^", markersize=3)

        ax_nodes.legend(fontsize=6, facecolor="#1a1a2e", labelcolor="white")
        ax_nodes.grid(True, alpha=0.15, color="#333355")

        # ── Panel C: Search Time ms ───────────────────────────────────────────
        ax_ms.set_title("Search Time per Segment (ms)", color="#aaaacc", fontsize=9)
        ax_ms.set_xlabel("Segment", color="#888899", fontsize=7)
        ax_ms.set_ylabel("ms", color="#888899", fontsize=7)

        for name in ALL_ALGOS:
            s = stats.get(name)
            if s is None or name == ALGO_NEURAL:
                continue
            color = _c(ALGO_COLORS[name])
            if s.seg_time_ms:
                xs = list(range(1, len(s.seg_time_ms) + 1))
                ax_ms.plot(xs, s.seg_time_ms, color=color,
                           linewidth=1.5, label=name, marker="D", markersize=3)

        ax_ms.legend(fontsize=6, facecolor="#1a1a2e", labelcolor="white")
        ax_ms.grid(True, alpha=0.15, color="#333355")

        # ── Panel D: Bar chart — best checkpoints per algo ────────────────────
        ax_bar.set_title("Best Checkpoints (All Algorithms)", color="#aaaacc", fontsize=9)
        ax_bar.set_ylabel("Checkpoints Reached", color="#888899", fontsize=7)

        names  = []
        values = []
        colors = []
        for name in ALL_ALGOS:
            s = stats.get(name)
            if s is None:
                continue
            names.append(name)
            if name == ALGO_NEURAL:
                values.append(max(s.gen_best) if s.gen_best else 0)
            else:
                values.append(s.checkpoints_reached)
            colors.append(_c(ALGO_COLORS[name]))

        if names:
            xs = np.arange(len(names))
            bars = ax_bar.bar(xs, values, color=colors,
                              edgecolor="#333355", linewidth=0.8, width=0.55)
            ax_bar.set_xticks(xs)
            ax_bar.set_xticklabels(names, fontsize=7, color="#aaaaaa")
            ax_bar.set_ylim(0, max(max(values) * 1.25, 5))
            for bar, val in zip(bars, values):
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(int(val)),
                    ha="center", va="bottom", fontsize=8, color="white"
                )
        ax_bar.grid(True, alpha=0.15, color="#333355", axis="y")

        self._fig.tight_layout(pad=2.0)

        # Render to numpy → pygame surface
        self._fig.canvas.draw()
        buf  = self._fig.canvas.buffer_rgba()
        arr  = np.frombuffer(buf, dtype=np.uint8).reshape(
            self._fig.canvas.get_width_height()[::-1] + (4,)
        )
        arr_rgb = arr[:, :, :3]   # drop alpha
        surf = pygame.surfarray.make_surface(arr_rgb.swapaxes(0, 1))

        with self._lock:
            self._surf = surf
            
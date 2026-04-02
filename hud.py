"""
hud.py — All pygame HUD / overlay drawing routines.
Imported by main.py only.
"""
import pygame
from constants import (
    ALL_ALGOS, ALGO_COLORS, ALGO_NEURAL,
    COINS, NUM_CHECKPOINTS,
    C_WHITE, C_GRAY, C_CYAN, C_GREEN, C_RED, C_YELLOW, C_ORANGE,
    CP_DONE_COLOR, CP_NEXT_COLOR, CP_WAIT_COLOR,
    get_font,
)
from stats import Stats
from typing import Dict


# ── Primitive helpers ──────────────────────────────────────────────────────────

def filled_rect(surf, color, rect, radius=10, alpha=200):
    s = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
    pygame.draw.rect(s, (*color[:3], alpha), (0, 0, rect[2], rect[3]),
                     border_radius=radius)
    surf.blit(s, (rect[0], rect[1]))


def text(surf, msg, font_name, color, x, y, align="left"):
    f = get_font(font_name)
    r = f.render(str(msg), True, color)
    if align == "center":
        x -= r.get_width()  // 2
    elif align == "right":
        x -= r.get_width()
    surf.blit(r, (x, y))
    return r.get_width(), r.get_height()


# ── Checkpoints ───────────────────────────────────────────────────────────────

def draw_checkpoints(win, next_cp_idx: int):
    """Colour each checkpoint based on reached / next / future."""
    for idx, cp in enumerate(COINS):
        if idx < next_cp_idx:
            color, r = CP_DONE_COLOR, 8
        elif idx == next_cp_idx:
            color, r = CP_NEXT_COLOR, 12
            pygame.draw.circle(win, color, cp, r + 5, 2)
        else:
            color, r = CP_WAIT_COLOR, 9
        pygame.draw.circle(win, color, cp, r)
        pygame.draw.circle(win, C_WHITE, cp, r, 1)
        f = get_font("cp")
        t = f.render(str(idx + 1), True, (0, 0, 0))
        win.blit(t, (cp[0] - t.get_width() // 2, cp[1] - t.get_height() // 2))


# ── Per-algorithm HUD panel ───────────────────────────────────────────────────

def draw_algo_panel(win, algo_name: str, stats: Stats, extra: dict,
                    x: int, y: int, show_sensors: bool, paused: bool):
    """
    Draw a stats panel for one algorithm in the top-left corner.
    extra = dict of extra key-value rows (e.g. generation, alive)
    """
    ac = ALGO_COLORS[algo_name]
    pw, ph = 305, 285
    filled_rect(win, (10, 10, 25), (x, y, pw, ph), radius=12, alpha=218)
    # Title bar
    filled_rect(win, ac, (x, y, pw, 36), radius=12, alpha=210)
    text(win, f"  {algo_name}", "main", (8, 8, 20),
         x + pw // 2, y + 7, align="center")

    cy = y + 46

    def row(label, val, vc=C_WHITE):
        nonlocal cy
        text(win, label, "small", C_GRAY,  x + 12,      cy)
        text(win, val,   "small", vc,       x + pw - 12, cy, align="right")
        cy += 22

    # Common rows
    row("Checkpoints",  f"{stats.checkpoints_reached}  /  {NUM_CHECKPOINTS}", C_GREEN)
    row("Laps",         stats.laps_completed,  C_CYAN)
    row("Total Time",   f"{stats.total_time_s:.1f} s")

    # Extra rows (algorithm-specific)
    for k, v in extra.items():
        row(k, str(v))

    # Divider
    cy += 2
    pygame.draw.line(win, (*ac, 80), (x + 10, cy), (x + pw - 10, cy), 1)
    cy += 6

    # Pathfinding-specific stats
    if algo_name != ALGO_NEURAL:
        row("Nodes Explored", f"{stats.total_nodes:,}",    C_YELLOW)
        row("Avg Search ms",  f"{stats.avg_search_ms:.1f}", C_ORANGE)
        row("Avg Path Len",   f"{int(stats.avg_path_len)}")
        row("Segments Done",  stats.segments_done)
    else:
        if stats.gen_best:
            row("Best (ever)",  max(stats.gen_best), C_YELLOW)
            row("Last Gen avg", f"{stats.gen_avg[-1]:.1f}" if stats.gen_avg else "–")

    # Status badge
    cy += 4
    if stats.crashed:
        status, sc = "● CRASHED", C_RED
    elif paused:
        status, sc = "⏸  PAUSED", C_YELLOW
    else:
        status, sc = "● RUNNING", C_GREEN
    text(win, status, "small", sc, x + 12, cy)


# ── Algorithm selector bar ────────────────────────────────────────────────────

def draw_algo_bar(win, current_algo: str, win_h: int):
    bw, bh, gap = 80, 26, 6
    total_w = len(ALL_ALGOS) * (bw + gap) - gap
    bx = 14
    by = win_h - bh - 36
    for i, name in enumerate(ALL_ALGOS):
        ac   = ALGO_COLORS[name]
        rect = (bx + i * (bw + gap), by, bw, bh)
        if name == current_algo:
            filled_rect(win, ac, rect, radius=7, alpha=230)
            text(win, name, "tiny", (8, 8, 20),
                 rect[0] + bw // 2, rect[1] + 6, align="center")
        else:
            filled_rect(win, (40, 40, 55), rect, radius=7, alpha=180)
            text(win, name, "tiny", ac,
                 rect[0] + bw // 2, rect[1] + 6, align="center")


# ── Bottom hint bar ───────────────────────────────────────────────────────────

def draw_hint_bar(win, win_w: int, win_h: int, show_sensors: bool):
    bh = 30
    filled_rect(win, (8, 8, 20), (0, win_h - bh, win_w, bh), radius=0, alpha=210)
    hint = ("[1]Neural  [2]A*  [3]Dijkstra  [4]BFS  [5]Greedy  "
            "[R]Reset  [S]Sensors  [G]Graph  [ESC]Quit")
    text(win, hint, "tiny", C_GRAY, win_w // 2, win_h - bh + 8, align="center")
    if show_sensors:
        text(win, "SENSORS ON", "tiny", (0, 255, 150), win_w - 100, win_h - bh + 8)


# ── Comparison summary table ──────────────────────────────────────────────────

def draw_comparison_table(win, stats_dict: Dict[str, Stats],
                          win_w: int, y_start: int = 300):
    """Small table in top-right with latest stats for all active algos."""
    cols  = ["Algo",   "CPs",  "Nodes",  "ms",   "Laps"]
    cw    = [80, 35,   70,      55,       38]
    tw    = sum(cw) + 8
    rows  = []
    for name in ALL_ALGOS:
        s = stats_dict.get(name)
        if s is None or (s.checkpoints_reached == 0 and not s.gen_best):
            continue
        best_cps = (max(s.gen_best) if s.gen_best else s.checkpoints_reached)
        rows.append((name, best_cps, s.total_nodes, s.avg_search_ms, s.laps_completed))

    if not rows:
        return

    row_h = 20
    th    = row_h * (len(rows) + 1) + 12
    tx    = win_w - tw - 14
    ty    = y_start
    filled_rect(win, (10, 10, 28), (tx - 4, ty - 4, tw + 8, th + 8),
                radius=8, alpha=215)

    # Header
    cx = tx
    for col, w in zip(cols, cw):
        text(win, col, "tiny", C_GRAY, cx, ty + 2)
        cx += w
    ty += row_h

    # Rows
    for (name, cps, nodes, ms, laps) in rows:
        ac = ALGO_COLORS.get(name, C_WHITE)
        cx = tx
        vals = [name, cps, f"{nodes:,}" if nodes else "–",
                f"{ms:.0f}" if ms else "–", laps]
        for val, w in zip(vals, cw):
            text(win, str(val), "tiny", ac, cx, ty + 2)
            cx += w
        ty += row_h
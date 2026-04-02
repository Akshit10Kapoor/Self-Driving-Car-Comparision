"""
constants.py — All shared constants, colours, fonts, track geometry.
Imported by every algorithm module and the dashboard.
"""
import numpy as np
import pygame

# ── Window ────────────────────────────────────────────────────────────────────
FPS = 60

# ── Checkpoints (19 coins, same as original) ──────────────────────────────────
COINS = np.array([
    (172, 109), (111,  64), ( 57, 107), ( 57, 464), (306, 702),
    (398, 666), (427, 493), (509, 462), (583, 518), (608, 692),
    (728, 675), (723, 375), (418, 347), (426, 250), (716, 232),
    (722,  78), (289,  73), (257, 379), (173, 362),
])
NUM_CHECKPOINTS = len(COINS)

# ── Car start ─────────────────────────────────────────────────────────────────
CAR_START_POS   = (180, 200)
FINISH_POSITION = (130, 250)

# ── Car physics ───────────────────────────────────────────────────────────────
CAR_MAX_VEL   = 4.0
CAR_ROT_VEL   = 4.0
CAR_ACCEL     = 0.10
SENSOR_COUNT  = 5
SENSOR_MAX    = 100        # pixels
CHECKPOINT_RADIUS = 52    # px — how close = "reached"

# ── Algorithm identifiers ─────────────────────────────────────────────────────
ALGO_NEURAL   = "Neural Net"
ALGO_ASTAR    = "A*"
ALGO_DIJKSTRA = "Dijkstra"
ALGO_BFS      = "BFS"
ALGO_GREEDY   = "Greedy"

ALL_ALGOS = [ALGO_NEURAL, ALGO_ASTAR, ALGO_DIJKSTRA, ALGO_BFS, ALGO_GREEDY]

# Per-algorithm accent colours
ALGO_COLORS = {
    ALGO_NEURAL:   (  0, 200, 255),   # cyan
    ALGO_ASTAR:    (255, 220,  60),   # yellow
    ALGO_DIJKSTRA: (255, 120,  40),   # orange
    ALGO_BFS:      (100, 255, 120),   # green
    ALGO_GREEDY:   (255,  80, 200),   # pink
}

# ── UI palette ────────────────────────────────────────────────────────────────
C_BG_DARK  = ( 12,  12,  22)
C_BG_PANEL = ( 20,  20,  35, 210)
C_WHITE    = (255, 255, 255)
C_GRAY     = (160, 160, 160)
C_CYAN     = (  0, 200, 255)
C_GREEN    = (100, 255, 120)
C_RED      = (255,  70,  70)
C_YELLOW   = (255, 220,  60)
C_ORANGE   = (255, 150,  40)

CP_DONE_COLOR = (100, 255, 100)
CP_NEXT_COLOR = (255,  70,  70)
CP_WAIT_COLOR = (255, 200,   0)
SENSOR_CLR    = (  0, 255, 150)
PATH_CLR      = (255, 255, 255)

# ── Fonts (initialised lazily after pygame.init) ──────────────────────────────
_fonts: dict = {}

def get_font(name: str) -> pygame.font.Font:
    """Return a cached font; call only after pygame.font.init()."""
    if name not in _fonts:
        _fonts[name] = {
            "main":  pygame.font.SysFont("consolas", 22, bold=True),
            "small": pygame.font.SysFont("consolas", 16),
            "tiny":  pygame.font.SysFont("consolas", 13),
            "cp":    pygame.font.SysFont("consolas", 12, bold=True),
            "big":   pygame.font.SysFont("consolas", 28, bold=True),
        }[name]
    return _fonts[name]
"""
main.py — Orchestrator for the AI Self-Driving Car Comparison.

Five algorithm modes (switch with number keys):
  [1]  Neural Network + Genetic Algorithm  (original)
  [2]  A* Pathfinding
  [3]  Dijkstra Pathfinding
  [4]  BFS Pathfinding
  [5]  Greedy Best-First Pathfinding

Other controls:
  [R]  Reset current algorithm
  [S]  Toggle sensor ray display
  [G]  Toggle live graph dashboard overlay
  [P]  Pause / unpause
  [ESC] Quit

Architecture:
  main.py
  ├── constants.py        shared colours, checkpoints, config
  ├── utils.py            pygame helpers (unchanged)
  ├── track.py            grid builder for pathfinding
  ├── stats.py            per-run statistics dataclass
  ├── neural_net.py       NeuralNetRunner  (NN + GA)
  ├── pathfinding_algos.py  pure search functions (A*, Dijkstra, BFS, Greedy)
  ├── pathfinding_car.py  PathfindingCar  (steers by waypoints)
  ├── hud.py              all pygame overlay drawing
  └── dashboard.py        live matplotlib graph (background thread)
"""

import sys
import pygame

from utils     import scale_image
from constants import (
    FPS, ALGO_NEURAL, ALGO_ASTAR, ALGO_DIJKSTRA, ALGO_BFS, ALGO_GREEDY,
    ALL_ALGOS, ALGO_COLORS,
    get_font,
)
import track as track_module
from stats           import Stats
from neural_net      import NeuralNetRunner
from pathfinding_car import PathfindingCar
from dashboard       import Dashboard
import hud


# ══════════════════════════════════════════════════════════════════════════════
#  ASSET LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_assets_raw():
    """Load images without convert_alpha — safe before display is created."""
    GRASS        = scale_image(pygame.image.load("imgs/grass.jpg"), 2.5)
    TRACK        = scale_image(pygame.image.load("imgs/track.png"), 0.9)
    TRACK_BORDER = scale_image(pygame.image.load("imgs/track-border.png"), 0.9)
    FINISH       = pygame.image.load("imgs/finish.png")
    RED_CAR      = scale_image(pygame.image.load("imgs/red-car.png"), 0.4)
    GREEN_CAR    = scale_image(pygame.image.load("imgs/green-car.png"), 0.4)
    return GRASS, TRACK, TRACK_BORDER, FINISH, RED_CAR, GREEN_CAR


def build_assets(GRASS, TRACK, TRACK_BORDER, FINISH, RED_CAR, GREEN_CAR):
    """Call AFTER pygame.display.set_mode() — convert_alpha is now safe."""
    FINISH_MASK       = pygame.mask.from_surface(FINISH)
    TRACK_BORDER_SURF = TRACK_BORDER.convert_alpha()
    TRACK_BORDER_MASK = pygame.mask.from_surface(TRACK_BORDER_SURF)

    FINISH_POS = (130, 250)

    IMAGES = [
        (GRASS,        (0, 0)),
        (FINISH,       FINISH_POS),
        (TRACK_BORDER, (0, 0)),
        (TRACK,        (0, 0)),
    ]

    return dict(
        grass=GRASS, track=TRACK, track_border=TRACK_BORDER,
        finish=FINISH, red_car=RED_CAR, green_car=GREEN_CAR,
        finish_mask=FINISH_MASK,
        track_border_surf=TRACK_BORDER_SURF,
        track_border_mask=TRACK_BORDER_MASK,
        finish_pos=FINISH_POS,
        images=IMAGES,
        width=TRACK.get_width(), height=TRACK.get_height(),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  RUNNER FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def make_pf_car(algo_name, assets, stats):
    return PathfindingCar(
        algo_name         = algo_name,
        red_surf          = assets["red_car"],
        green_surf        = assets["green_car"],
        track_border_surf = assets["track_border_surf"],
        track_border_mask = assets["track_border_mask"],
        stats             = stats,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pygame.font.init()
    pygame.init()

    # Load raw images first (no convert_alpha yet - display not created)
    raw = load_assets_raw()
    W, H = raw[1].get_width(), raw[1].get_height()

    # Create display window FIRST - convert_alpha needs this
    WIN = pygame.display.set_mode((W, H))
    pygame.display.set_caption("AI Self-Driving Car — Algorithm Comparison")

    # NOW safe to call convert_alpha
    assets = build_assets(*raw)

    # Build track grid (needed by all pathfinding algos)
    track_module.build_grid(assets["track_border_surf"])

    # ── Shared stats objects (persist across resets for comparison) ───────────
    all_stats: dict[str, Stats] = {name: Stats(algo_name=name) for name in ALL_ALGOS}

    # ── Create runners ────────────────────────────────────────────────────────
    nn_runner = NeuralNetRunner(
        red_surf          = assets["red_car"],
        green_surf        = assets["green_car"],
        track_border_surf = assets["track_border_surf"],
        track_border_mask = assets["track_border_mask"],
        finish_mask       = assets["finish_mask"],
    )
    # Attach Neural Net runner's stats to shared dict
    all_stats[ALGO_NEURAL] = nn_runner.stats

    pf_cars: dict[str, PathfindingCar] = {}
    for name in [ALGO_ASTAR, ALGO_DIJKSTRA, ALGO_BFS, ALGO_GREEDY]:
        pf_cars[name] = make_pf_car(name, assets, all_stats[name])

    # ── Dashboard (live graphs) ───────────────────────────────────────────────
    dash = Dashboard(all_stats)
    dash.start()

    # ── App state ─────────────────────────────────────────────────────────────
    current_algo  = ALGO_NEURAL
    show_sensors  = True
    show_graph    = False
    paused        = False

    clock = pygame.time.Clock()

    print("\n" + "="*60)
    print("  AI Self-Driving Car — Algorithm Comparison")
    print("="*60)
    print("  [1] Neural Net+GA   [2] A*   [3] Dijkstra")
    print("  [4] BFS             [5] Greedy Best-First")
    print("  [R] Reset   [S] Sensors   [G] Graph   [ESC] Quit")
    print("="*60 + "\n")

    running = True
    while running:
        clock.tick(FPS)

        # ── Events ────────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    running = False

                # Switch algorithm
                elif k == pygame.K_1:
                    current_algo = ALGO_NEURAL
                    print(f"→ Switched to {current_algo}")
                elif k == pygame.K_2:
                    current_algo = ALGO_ASTAR
                    print(f"→ Switched to {current_algo}")
                elif k == pygame.K_3:
                    current_algo = ALGO_DIJKSTRA
                    print(f"→ Switched to {current_algo}")
                elif k == pygame.K_4:
                    current_algo = ALGO_BFS
                    print(f"→ Switched to {current_algo}")
                elif k == pygame.K_5:
                    current_algo = ALGO_GREEDY
                    print(f"→ Switched to {current_algo}")

                # Reset
                elif k == pygame.K_r:
                    print(f"[Reset] {current_algo}")
                    if current_algo == ALGO_NEURAL:
                        nn_runner.reset()
                        all_stats[ALGO_NEURAL] = nn_runner.stats
                    else:
                        new_stats = Stats(algo_name=current_algo)
                        all_stats[current_algo] = new_stats
                        pf_cars[current_algo] = make_pf_car(
                            current_algo, assets, new_stats
                        )

                elif k == pygame.K_s:
                    show_sensors = not show_sensors
                elif k == pygame.K_g:
                    show_graph = not show_graph
                elif k == pygame.K_p:
                    paused = not paused

        # ── Update active algorithm ───────────────────────────────────────────
        if not paused:
            if current_algo == ALGO_NEURAL:
                gen_done = nn_runner.update(WIN, assets["images"])
                # (nn_runner handles its own drawing)
            else:
                # Draw world manually for pathfinding modes
                for img, pos in assets["images"]:
                    WIN.blit(img, pos)

                car = pf_cars[current_algo]

                # Draw planned path
                car.draw_path(WIN, ALGO_COLORS[current_algo])

                # Update car
                car.update()

                # Draw sensors
                if show_sensors:
                    car.draw_sensors(WIN)

                # Draw car
                car.draw(WIN)

                # Auto-restart if crashed
                if car.damage:
                    # Keep stats, just reset car position
                    car._reset_state()
                    car.stats.crashed = False

                # Draw checkpoints
                hud.draw_checkpoints(WIN, car.checkpoint_idx)
        else:
            # Even when paused, redraw last frame
            if current_algo == ALGO_NEURAL:
                for img, pos in assets["images"]:
                    WIN.blit(img, pos)
            else:
                for img, pos in assets["images"]:
                    WIN.blit(img, pos)
                car = pf_cars[current_algo]
                car.draw_path(WIN, ALGO_COLORS[current_algo])
                if show_sensors:
                    car.draw_sensors(WIN)
                car.draw(WIN)
                hud.draw_checkpoints(WIN, car.checkpoint_idx)

        # ── HUD overlays (always drawn on top) ───────────────────────────────
        # Main algorithm panel
        if current_algo == ALGO_NEURAL:
            extra = nn_runner.get_hud_data()
            hud.draw_algo_panel(
                WIN, current_algo, nn_runner.stats,
                extra={
                    "Generation": extra["generation"],
                    "Alive":      extra["alive"],
                    "Best Score": extra["best_score"],
                    "Epoch Time": f"{extra['epoch_time']:.1f}s",
                },
                x=14, y=14,
                show_sensors=show_sensors, paused=paused,
            )
        else:
            car = pf_cars[current_algo]
            hud.draw_algo_panel(
                WIN, current_algo, car.stats,
                extra={"Speed": f"{car.vel:.1f} px/fr"},
                x=14, y=14,
                show_sensors=show_sensors, paused=paused,
            )

        # Algo selector bar + hints
        hud.draw_algo_bar(WIN, current_algo, H)
        hud.draw_hint_bar(WIN, W, H, show_sensors)

        # Comparison table (top-right)
        hud.draw_comparison_table(WIN, all_stats, W, y_start=14)

        # Live graph overlay
        if show_graph:
            graph_surf = dash.get_surface()
            if graph_surf is not None:
                gw = min(graph_surf.get_width(), W - 20)
                gh = min(graph_surf.get_height(), H - 60)
                scaled = pygame.transform.smoothscale(graph_surf, (gw, gh))
                # Semi-transparent backdrop
                backdrop = pygame.Surface((gw + 8, gh + 8), pygame.SRCALPHA)
                backdrop.fill((8, 8, 18, 230))
                WIN.blit(backdrop, (W // 2 - gw // 2 - 4, 28))
                WIN.blit(scaled,   (W // 2 - gw // 2,     32))
                # Close hint
                hud.text(WIN, "[G] close graph", "tiny", (100, 100, 120),
                          W // 2, 36, align="center")

        pygame.display.flip()

    # ── Shutdown ──────────────────────────────────────────────────────────────
    dash.stop()
    pygame.quit()

    # Print final comparison
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    hdr = f"{'Algorithm':<14} {'Best CPs':>8} {'Laps':>5} {'Nodes':>10} {'ms/seg':>8}"
    print(hdr)
    print("-" * 60)
    for name in ALL_ALGOS:
        s = all_stats[name]
        if name == ALGO_NEURAL:
            best_cps = max(s.gen_best) if s.gen_best else 0
        else:
            best_cps = s.checkpoints_reached
        print(
            f"{name:<14} {best_cps:>8} {s.laps_completed:>5} "
            f"{s.total_nodes:>10,} {s.avg_search_ms:>8.1f}"
        )
    print("=" * 60)
    sys.exit(0)


if __name__ == "__main__":
    main()
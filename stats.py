"""
stats.py — Per-run statistics recorder.
Every algorithm runner holds one Stats object and updates it each frame / search.
The dashboard reads these to plot live graphs.
"""
import time
from dataclasses import dataclass, field
from typing import List


@dataclass
class Stats:
    algo_name: str = ""

    # ── Per-segment (checkpoint-to-checkpoint) logs ───────────────────────────
    seg_nodes:    List[int]   = field(default_factory=list)   # nodes explored
    seg_time_ms:  List[float] = field(default_factory=list)   # search duration
    seg_path_len: List[int]   = field(default_factory=list)   # raw path length

    # ── Per-generation logs (Neural Net only) ─────────────────────────────────
    gen_best:  List[int] = field(default_factory=list)        # best checkpoints
    gen_avg:   List[float] = field(default_factory=list)      # avg checkpoints

    # ── Aggregate ─────────────────────────────────────────────────────────────
    checkpoints_reached: int   = 0
    laps_completed:      int   = 0
    total_time_s:        float = 0.0
    crashed:             bool  = False
    start_ts:            float = field(default_factory=time.perf_counter)

    def reset(self):
        self.__init__(algo_name=self.algo_name)
        self.start_ts = time.perf_counter()

    # ── Helpers called by runners ─────────────────────────────────────────────
    def record_segment(self, nodes: int, ms: float, path_len: int):
        self.seg_nodes.append(nodes)
        self.seg_time_ms.append(ms)
        self.seg_path_len.append(path_len)

    def record_generation(self, best: int, avg: float):
        self.gen_best.append(best)
        self.gen_avg.append(avg)

    def tick(self):
        self.total_time_s = time.perf_counter() - self.start_ts

    # ── Derived properties ────────────────────────────────────────────────────
    @property
    def total_nodes(self) -> int:
        return sum(self.seg_nodes)

    @property
    def avg_search_ms(self) -> float:
        return sum(self.seg_time_ms) / len(self.seg_time_ms) if self.seg_time_ms else 0.0

    @property
    def avg_path_len(self) -> float:
        return sum(self.seg_path_len) / len(self.seg_path_len) if self.seg_path_len else 0.0

    @property
    def segments_done(self) -> int:
        return len(self.seg_nodes)

    def summary(self) -> dict:
        return {
            "algo":   self.algo_name,
            "cps":    self.checkpoints_reached,
            "laps":   self.laps_completed,
            "time_s": round(self.total_time_s, 2),
            "nodes":  self.total_nodes,
            "ms":     round(self.avg_search_ms, 2),
            "path":   round(self.avg_path_len, 1),
            "crashed": self.crashed,
        }
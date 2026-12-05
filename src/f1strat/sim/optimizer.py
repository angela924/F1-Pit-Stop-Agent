"""Exhaustive strategy optimizer (the reference method).

Enumerates every 0-, 1-, 2- and 3-stop strategy (3-stop optionally on a coarser lap
grid via ``three_stop_lap_step``; the default 1 is exact) for every compound sequence
that obeys the rules. Costs use pre-computed stint-time tables, so a full search over
~10^5 strategies takes well under a second.

The optimizer's answer is the *simulator-optimal* strategy. It is optimal only
with respect to the simulator's assumptions — that is the proposal's
reference, not the real-world optimum (see docs/DESIGN.md, "circularity").
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .simulator import Simulator
from .state import RaceState
from .strategy import DRY, Stop, describe, strategy_to_list


@dataclass
class Candidate:
    total_time: float
    strategy: tuple[Stop, ...]

    def to_dict(self) -> dict:
        return {
            "predicted_remaining_time_s": round(self.total_time, 2),
            "n_stops": len(self.strategy),
            "strategy": strategy_to_list(self.strategy),
            "description": describe(self.strategy),
        }


class Optimizer:
    def __init__(self, simulator: Simulator, max_stops: int = 3, three_stop_lap_step: int = 2) -> None:
        self.sim = simulator
        self.max_stops = max_stops
        self.three_stop_lap_step = max(1, int(three_stop_lap_step))

    # ------------------------------------------------------------------ tables
    def _tables(self, state: RaceState, anchor: float):
        m, N, L = self.sim.model, state.total_laps, state.current_lap
        comps = [c for c in state.available_compounds if c in m.base]
        lim = self.sim.max_stint_laps
        # first[p] = time for laps L+1..p on the current set (p = L..N)
        first = np.full(N + 2, np.inf)
        limit0 = max(lim.get(state.compound, 10**6), state.tyre_age + 1)
        for p in range(L + 1, N + 1):
            n = p - L
            if state.tyre_age + n <= limit0:
                first[p] = m.stint_time(state.compound, L + 1, state.tyre_age + 1, n) + anchor * n
        # fresh[c][s, e] = laps s..e on a new set of c
        fresh = {}
        s_idx, e_idx = np.meshgrid(np.arange(N + 2), np.arange(N + 2), indexing="ij")
        n = (e_idx - s_idx + 1).astype(float)
        a0 = self.sim.new_tyre_age - 1
        sum_lap = n * s_idx + n * (n - 1) / 2.0
        sum_age = n * a0 + n * (n + 1) / 2.0
        sum_age2 = n * a0**2 + a0 * n * (n + 1) + n * (n + 1) * (2 * n + 1) / 6.0
        for c in comps:
            tab = n * (m.base[c] + anchor) + m.lap_coef * sum_lap + m.lin[c] * sum_age + m.quad[c] * sum_age2
            bad = (n < 1) | (n > lim.get(c, 10**6))
            fresh[c] = np.where(bad, np.inf, tab)
        return comps, first, fresh

    def _rule_ok(self, state: RaceState, seq: tuple[str, ...]) -> bool:
        if not self.sim.require_two_compounds:
            return True
        used = {c for c in state.compounds_used if c in DRY} | {c for c in seq if c in DRY}
        return len(used) >= 2

    # ------------------------------------------------------------------ search
    def enumerate(self, state: RaceState, max_stops: int | None = None,
                  anchor: float | None = None) -> list[tuple[np.ndarray, np.ndarray, tuple[str, ...]]]:
        """All valid candidates as blocks ``(times (M,), pit_laps (M, k), compound_seq)``.

        Strategy objects are only built for the winners (see :meth:`_materialise`), which keeps
        an exact 3-stop search (~5x10^5 candidates) fast.
        """
        max_stops = self.max_stops if max_stops is None else max_stops
        anchor = self.sim.pace_anchor(state) if anchor is None else anchor
        comps, first, fresh = self._tables(state, anchor)
        N, L, pl = state.total_laps, state.current_lap, state.pit_loss
        pit_range = np.arange(L + 1, N)  # valid pit laps L+1 .. N-1
        blocks: list[tuple[np.ndarray, np.ndarray, tuple[str, ...]]] = []

        if self._rule_ok(state, ()) and np.isfinite(first[N]):
            blocks.append((np.array([first[N]]), np.zeros((1, 0), dtype=int), ()))

        for k in range(1, max_stops + 1):
            laps = pit_range if k < 3 else pit_range[:: self.three_stop_lap_step]
            if len(laps) < k:
                break
            P = np.array(list(itertools.combinations(laps, k)), dtype=int)  # (M, k)
            head = first[P[:, 0]] + k * pl
            ok_head = np.isfinite(head)
            if not ok_head.any():
                continue
            P, head = P[ok_head], head[ok_head]
            for seq in itertools.product(comps, repeat=k):
                if not self._rule_ok(state, seq):
                    continue
                cost = head.copy()
                for i in range(k):
                    end = P[:, i + 1] if i + 1 < k else N
                    cost += fresh[seq[i]][P[:, i] + 1, end]
                ok = np.isfinite(cost)
                if ok.any():
                    blocks.append((cost[ok], P[ok], seq))
        return blocks

    @staticmethod
    def _materialise(blocks, top_k: int) -> list[Candidate]:
        if not blocks:
            return []
        times = np.concatenate([b[0] for b in blocks])
        owner = np.concatenate([np.full(len(b[0]), j) for j, b in enumerate(blocks)])
        row = np.concatenate([np.arange(len(b[0])) for b in blocks])
        k = min(top_k, len(times))
        idx = np.argpartition(times, k - 1)[:k]
        idx = idx[np.argsort(times[idx], kind="stable")]
        out = []
        for i in idx:
            _, P, seq = blocks[owner[i]]
            out.append(Candidate(float(times[i]), tuple(Stop(int(p), c) for p, c in zip(P[row[i]], seq))))
        return out

    def optimize(self, state: RaceState, top_k: int = 10, max_stops: int | None = None) -> list[Candidate]:
        return self._materialise(self.enumerate(state, max_stops), top_k)

    def best(self, state: RaceState) -> Candidate | None:
        res = self.optimize(state, top_k=1)
        return res[0] if res else None

    def count_candidates(self, state: RaceState) -> int:
        return int(sum(len(b[0]) for b in self.enumerate(state)))

    def best_completion(self, state: RaceState, first_stop: Stop | None) -> Candidate | None:
        """Best full strategy whose next action is ``first_stop`` (``None`` = never stop again).

        Used to score methods that only commit to the *next* stop: the rest of the race is
        filled in optimally, so the score isolates the quality of the next-stop decision.
        Exact: cost of the current stint up to the stop + pit loss + optimal remainder from
        the virtual state just after the stop (same pace anchor as the real state).
        Returns ``None`` if the stop itself is infeasible.
        """
        if first_stop is None:
            r = self.sim.simulate(state, [])
            return Candidate(r.total_time, ()) if r.valid else None
        m, L, p, N = self.sim.model, state.current_lap, first_stop.lap, state.total_laps
        if not (state.earliest_pit_lap <= p <= state.latest_pit_lap):
            return None
        if first_stop.compound not in state.available_compounds or first_stop.compound not in m.base:
            return None
        limit0 = max(self.sim.max_stint_laps.get(state.compound, 10**6), state.tyre_age + 1)
        if state.tyre_age + (p - L) > limit0:
            return None
        anchor = self.sim.pace_anchor(state)
        head = m.stint_time(state.compound, L + 1, state.tyre_age + 1, p - L) + anchor * (p - L)
        after = RaceState(
            current_lap=p, total_laps=N, compound=first_stop.compound,
            tyre_age=self.sim.new_tyre_age - 1, pit_loss=state.pit_loss,
            available_compounds=state.available_compounds,
            compounds_used=list(dict.fromkeys(state.compounds_used + [first_stop.compound])),
            stops_made=state.stops_made + 1, driver=state.driver,
        )
        rest = self._materialise(self.enumerate(after, max_stops=self.max_stops - 1, anchor=anchor), 1)
        if not rest:
            return None
        return Candidate(float(head + state.pit_loss + rest[0].total_time), (first_stop,) + rest[0].strategy)

"""Structured race state — the only input every decision method receives.

The state describes the situation at the END of ``current_lap`` (that lap is
complete). The earliest possible pit stop is therefore at the end of
``current_lap + 1``: by the time the lap is over, the car is past pit entry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RaceState:
    current_lap: int
    total_laps: int
    compound: str
    tyre_age: int                       # laps on the current set, incl. current_lap
    pit_loss: float                     # seconds lost by a green-flag stop
    available_compounds: list[str] = field(default_factory=lambda: ["SOFT", "MEDIUM", "HARD"])
    compounds_used: list[str] = field(default_factory=list)   # incl. current compound
    stops_made: int = 0
    recent_laps: list[dict] = field(default_factory=list)     # [{lap, lap_time, tyre_age, compound}], newest last
    position: int | None = None
    gap_ahead: float | None = None      # seconds to the car ahead (None if leading / unknown)
    gap_behind: float | None = None     # seconds to the car behind
    gaps_behind: list[float] = field(default_factory=list)   # cumulative gaps to all cars behind, nearest first
    driver: str | None = None
    race_name: str | None = None

    def __post_init__(self) -> None:
        self.compound = self.compound.upper()
        self.available_compounds = [c.upper() for c in self.available_compounds]
        used = [c.upper() for c in self.compounds_used]
        if self.compound not in used:
            used.append(self.compound)
        self.compounds_used = used
        if self.current_lap < 0 or self.current_lap >= self.total_laps:
            raise ValueError(f"current_lap must be in [0, total_laps), got {self.current_lap}/{self.total_laps}")
        if self.tyre_age < 0:
            raise ValueError("tyre_age must be >= 0")

    # ------------------------------------------------------------------ derived
    @property
    def laps_remaining(self) -> int:
        return self.total_laps - self.current_lap

    @property
    def earliest_pit_lap(self) -> int:
        return self.current_lap + 1

    @property
    def latest_pit_lap(self) -> int:
        return self.total_laps - 1

    @property
    def recent_lap_times(self) -> list[float]:
        return [round(float(r["lap_time"]), 3) for r in self.recent_laps]

    def cars_within_pit_loss_behind(self) -> int:
        return sum(1 for g in self.gaps_behind if g < self.pit_loss)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["laps_remaining"] = self.laps_remaining
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RaceState":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**d)

    def to_prompt(self) -> str:
        """Compact, unambiguous text block for LLM prompts."""
        lines = [
            f"Race: {self.race_name or 'n/a'}   Driver: {self.driver or 'n/a'}",
            f"Lap {self.current_lap} of {self.total_laps} completed ({self.laps_remaining} laps remaining).",
            f"Current tyre: {self.compound}, {self.tyre_age} laps old. Pit stops made so far: {self.stops_made}.",
            f"Compounds used so far: {', '.join(self.compounds_used)}. Available dry compounds: {', '.join(self.available_compounds)}.",
            f"Estimated pit-stop time loss: {self.pit_loss:.1f} s.",
            f"Recent lap times (oldest to newest): {', '.join(f'{t:.3f}' for t in self.recent_lap_times) or 'n/a'}",
            f"Position: {self.position if self.position is not None else 'n/a'}; "
            f"gap ahead: {self._fmt_gap(self.gap_ahead)}; gap behind: {self._fmt_gap(self.gap_behind)}.",
            f"Cars currently within one pit loss behind: {self.cars_within_pit_loss_behind()}.",
            f"Valid pit laps: {self.earliest_pit_lap}..{self.latest_pit_lap} (a pit on lap p means entering the pits at the end of lap p).",
        ]
        return "\n".join(lines)

    @staticmethod
    def _fmt_gap(g: float | None) -> str:
        return "n/a" if g is None else f"{g:.1f}s"

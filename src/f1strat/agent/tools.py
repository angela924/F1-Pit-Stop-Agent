"""Tools exposed to the LLM agent.

Main condition (the proposal's design): the agent gets the *simulator* only.
It must decide which strategies to evaluate; it cannot ask for the optimum.

Ablation: ``expose_optimizer=True`` adds ``optimize_strategy``. With it the
agent can trivially copy the reference, so that run measures instruction
following / overhead, not search quality. Report it separately.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..sim.optimizer import Optimizer
from ..sim.simulator import Simulator
from ..sim.state import RaceState
from ..sim.strategy import make_strategy

MAX_STRATEGIES_PER_CALL = 12


def _stops_schema(compounds: list[str]) -> dict:
    return {
        "type": "array",
        "description": "Ordered future pit stops. Empty array = no more stops.",
        "items": {
            "type": "object",
            "properties": {
                "lap": {"type": "integer", "description": "Enter the pits at the end of this lap."},
                "compound": {"type": "string", "enum": compounds},
            },
            "required": ["lap", "compound"],
        },
    }


def tool_specs(compounds: list[str], expose_optimizer: bool = False) -> list[dict]:
    specs = [
        {
            "name": "simulate_strategy",
            "description": (
                "Simulate the rest of the race for ONE strategy. Returns predicted remaining race time "
                "in seconds, per-stint breakdown, and any rule violations."
            ),
            "parameters": {"type": "object", "properties": {"stops": _stops_schema(compounds)}, "required": ["stops"]},
        },
        {
            "name": "compare_strategies",
            "description": (
                f"Simulate up to {MAX_STRATEGIES_PER_CALL} strategies at once and return them sorted by predicted "
                "remaining race time, with the gap to the fastest. Use this to scan pit windows and compounds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategies": {
                        "type": "array",
                        "maxItems": MAX_STRATEGIES_PER_CALL,
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "stops": _stops_schema(compounds)},
                            "required": ["stops"],
                        },
                    }
                },
                "required": ["strategies"],
            },
        },
        {
            "name": "tyre_model_info",
            "description": (
                "Return the fitted tyre model: relative fresh-tyre pace per compound, seconds lost vs a fresh tyre "
                "at several ages, maximum stint lengths, and this car's current pace offset."
            ),
            "parameters": {
                "type": "object",
                "properties": {"compound": {"type": "string", "enum": compounds, "description": "Optional; omit for all."}},
            },
        },
    ]
    if expose_optimizer:
        specs.append(
            {
                "name": "optimize_strategy",
                "description": "Exhaustively search all strategies and return the top-k by predicted remaining time.",
                "parameters": {
                    "type": "object",
                    "properties": {"top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
                },
            }
        )
    return specs


class ToolFormatError(ValueError):
    """Malformed tool arguments, reported to the model with the expected format (informative mode)."""


def _stop_hint(compounds: list[str]) -> str:
    return (f'Each stop must be an object {{"lap": <int>, "compound": <one of {compounds}>}}, '
            f'e.g. {{"lap": 18, "compound": "{compounds[-1]}"}}. Use an empty list for "no more stops".')


def parse_stops(stops, compounds: list[str], where: str = "stops"):
    """Strict parse of a ``stops`` argument with a model-readable error message (informative mode)."""
    if not isinstance(stops, list):
        raise ToolFormatError(f"{where} must be a list of stop objects, got {type(stops).__name__} {stops!r}. "
                              + _stop_hint(compounds))
    for k, s in enumerate(stops):
        if not isinstance(s, dict) or "lap" not in s or "compound" not in s:
            raise ToolFormatError(f"{where}[{k}] is {s!r}. " + _stop_hint(compounds))
        try:
            int(s["lap"])
        except (TypeError, ValueError):
            raise ToolFormatError(f"{where}[{k}].lap must be an integer, got {s['lap']!r}. "
                                  + _stop_hint(compounds)) from None
    return make_strategy(stops)


@dataclass
class ToolBox:
    simulator: Simulator
    optimizer: Optimizer
    state: RaceState
    expose_optimizer: bool = False
    # False (default, = main experiment): a malformed argument returns the raw Python exception and aborts the
    # whole call. True (ablation "informative tool errors"): each malformed strategy gets an error naming the
    # expected format, and the other strategies in the same call are still evaluated.
    informative_errors: bool = False
    n_calls: int = 0
    n_strategies_evaluated: int = 0
    log: list[dict] = field(default_factory=list)

    def specs(self) -> list[dict]:
        return tool_specs(self.state.available_compounds, self.expose_optimizer)

    def execute(self, name: str, arguments: dict) -> str:
        """Run a tool; always returns a JSON string (errors included, so the model can recover)."""
        self.n_calls += 1
        try:
            if name == "simulate_strategy":
                result = self._simulate(arguments.get("stops", []))
            elif name == "compare_strategies":
                result = self._compare(arguments.get("strategies", []))
            elif name == "tyre_model_info":
                result = self._model_info(arguments.get("compound"))
            elif name == "optimize_strategy" and self.expose_optimizer:
                k = int(arguments.get("top_k", 5))
                result = {"results": [c.to_dict() for c in self.optimizer.optimize(self.state, top_k=max(1, min(k, 10)))]}
            else:
                result = {"error": f"unknown tool {name!r}"}
        except Exception as exc:  # noqa: BLE001 - report any bad argument back to the model
            result = {"error": f"{type(exc).__name__}: {exc}"}
        text = json.dumps(result)
        self.log.append({"tool": name, "arguments": arguments, "result": result})
        return text

    # ------------------------------------------------------------------ tools
    def _simulate(self, stops) -> dict:
        if self.informative_errors:
            try:
                strategy = parse_stops(stops, self.state.available_compounds)
            except ToolFormatError as exc:
                return {"error": f"invalid arguments: {exc}"}
        else:
            strategy = make_strategy(stops)
        self.n_strategies_evaluated += 1
        return self.simulator.simulate(self.state, strategy).to_dict()

    def _compare(self, strategies) -> dict:
        if self.informative_errors and not isinstance(strategies, list):
            return {"error": "invalid arguments: 'strategies' must be a list of objects "
                             '{"name": <str>, "stops": [...]}. ' + _stop_hint(self.state.available_compounds)}
        if len(strategies) > MAX_STRATEGIES_PER_CALL:
            strategies = strategies[:MAX_STRATEGIES_PER_CALL]
        rows = []
        for i, s in enumerate(strategies):
            name = (s.get("name") if isinstance(s, dict) else None) or f"strategy_{i + 1}"
            if self.informative_errors:
                try:
                    if not isinstance(s, dict):
                        raise ToolFormatError(f"strategies[{i}] must be an object with a 'stops' list, got {s!r}. "
                                              + _stop_hint(self.state.available_compounds))
                    strategy = parse_stops(s.get("stops", []), self.state.available_compounds,
                                           where=f"strategies[{i}].stops")
                except ToolFormatError as exc:
                    rows.append({"valid": False, "errors": [f"invalid format: {exc}"],
                                 "predicted_remaining_time_s": None, "name": name})
                    continue
            else:
                strategy = make_strategy(s.get("stops", []))
            self.n_strategies_evaluated += 1
            r = self.simulator.simulate(self.state, strategy).to_dict()
            r["name"] = name
            r.pop("stints", None)
            rows.append(r)
        valid = [r for r in rows if r["valid"]]
        valid.sort(key=lambda r: r["predicted_remaining_time_s"])
        if valid:
            best = valid[0]["predicted_remaining_time_s"]
            for r in valid:
                r["gap_to_best_s"] = round(r["predicted_remaining_time_s"] - best, 2)
        invalid = [r for r in rows if not r["valid"]]
        return {"results": valid + invalid, "n_valid": len(valid), "n_invalid": len(invalid)}

    def _model_info(self, compound: str | None) -> dict:
        m = self.simulator.model
        comps = [compound.upper()] if compound else [c for c in self.state.available_compounds if c in m.base]
        ref = min(m.base[c] for c in comps)
        return {
            "fuel_and_track_effect_s_per_lap": round(m.lap_coef, 4),
            "this_car_pace_offset_s_per_lap": round(self.simulator.pace_anchor(self.state), 3),
            "max_stint_laps": {c: self.simulator.max_stint_laps.get(c) for c in comps},
            "compounds": {
                c: {
                    "fresh_pace_vs_fastest_s": round(m.base[c] - ref, 3),
                    "loss_vs_fresh_s_at_age": {str(a): round(d, 2) for a, d in m.degradation_table(c)},
                }
                for c in comps
            },
            "model_residual_sd_s": round(m.residual_sd, 3) if m.residual_sd == m.residual_sd else None,
        }

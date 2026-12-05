"""Robust extraction of the JSON decision from free-form model output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..sim.strategy import Stop

FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
COMMENT = re.compile(r"//[^\n]*")


@dataclass
class ParsedDecision:
    ok: bool
    plan: tuple[Stop, ...] | None = None       # full remaining plan, if given
    next_stop: Stop | None = None              # first stop (None = no more stops)
    plan_complete: bool = False                # True if a full plan was given
    confidence: str | None = None
    rationale: str = ""
    errors: list[str] = field(default_factory=list)


def _candidate_objects(text: str) -> list[str]:
    cands = FENCED.findall(text)
    if cands:
        return cands[::-1]  # last fenced block first
    # fall back to the last balanced {...} in the text
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start : i + 1])
    return out[::-1]


def _to_stop(lap, compound) -> Stop:
    return Stop(int(lap), str(compound).upper())


def parse_decision(text: str) -> ParsedDecision:
    for raw in _candidate_objects(text or ""):
        try:
            obj = json.loads(COMMENT.sub("", raw))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not ({"pit_lap", "plan"} & obj.keys()):
            continue
        errors: list[str] = []
        plan = None
        if isinstance(obj.get("plan"), list):
            try:
                plan = tuple(_to_stop(s["lap"], s["compound"]) for s in obj["plan"])
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"bad plan entry: {exc}")
                plan = None
        next_stop = None
        if obj.get("pit_lap") is not None and obj.get("next_compound"):
            try:
                next_stop = _to_stop(obj["pit_lap"], obj["next_compound"])
            except (TypeError, ValueError) as exc:
                errors.append(f"bad pit_lap/next_compound: {exc}")
        if plan is not None:
            first = plan[0] if plan else None
            if obj.get("pit_lap") is not None and first != next_stop:
                errors.append("pit_lap/next_compound disagree with plan[0]; using plan")
            next_stop = first
        return ParsedDecision(
            ok=True,
            plan=plan,
            next_stop=next_stop,
            plan_complete=plan is not None,
            confidence=obj.get("confidence"),
            rationale=str(obj.get("rationale", "")),
            errors=errors,
        )
    return ParsedDecision(ok=False, errors=["no parseable JSON decision found"])

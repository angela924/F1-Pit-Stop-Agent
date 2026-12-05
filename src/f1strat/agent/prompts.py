"""Prompt templates. Kept in one file so prompt changes are easy to diff and ablate."""

from __future__ import annotations

import json

from ..sim.state import RaceState

ANSWER_FORMAT = """\
Finish with ONE JSON object in a ```json fenced block and nothing after it:
{
  "pit_lap": <int or null>,          // next pit lap (enter pits at end of this lap); null = no more stops
  "next_compound": <one of the available dry compounds, or null>,
  "plan": [{"lap": <int>, "compound": <str>}, ...],   // ALL remaining stops in order; [] = no more stops
  "confidence": "low"|"medium"|"high",
  "rationale": "<two or three sentences>"
}
"pit_lap"/"next_compound" must equal the first entry of "plan"."""

RULES = """\
Rules and assumptions:
- Objective: minimise the car's predicted remaining race time. Track position, traffic and rivals are NOT part of the objective.
- Dry race; no Safety Car, VSC or red flag will occur.
- The car must use at least two different dry compounds over the whole race (compounds already used count).
- A pit on lap p means entering the pits at the end of lap p; valid pit laps are given in the state.
- Each stop costs the stated pit-loss time. New tyres start fresh (age 1 on the out-lap).
- Tyres degrade with age; softer compounds are faster when fresh but degrade faster.
- Maximum stint lengths per compound apply (given by the tools or in the model summary)."""

AGENT_SYSTEM = f"""\
You are a Formula 1 race strategist. You decide when the car should pit next and which dry compound to fit.

{RULES}

You have tools that run a numerical race simulator. Use them; do not guess lap-time arithmetic.
Suggested process:
1. Optionally call tyre_model_info to see compound pace and degradation.
2. Use compare_strategies to scan a broad set of candidates: 0, 1 and 2 stops (3 if plausible),
   different compounds, and pit laps spread across the valid window.
3. Refine around the fastest candidates (neighbouring pit laps, alternative compounds).
4. Stop when further refinement changes the predicted time by less than about 0.5 s, or the tool budget runs out.

{ANSWER_FORMAT}"""

DIRECT_SYSTEM = f"""\
You are a Formula 1 race strategist. You decide when the car should pit next and which dry compound to fit.
You have NO tools: reason from the numbers provided.

{RULES}

{ANSWER_FORMAT}"""


def user_prompt(state: RaceState, model_summary: str | None = None, max_stint_laps: dict | None = None) -> str:
    parts = ["Current race state:", state.to_prompt()]
    if max_stint_laps:
        parts.append("Maximum stint lengths: " + ", ".join(f"{c} {n} laps" for c, n in max_stint_laps.items()))
    if model_summary:
        parts += ["", model_summary]
    parts += [
        "",
        "Machine-readable copy of the state:",
        "<state_json>" + json.dumps(state.to_dict()) + "</state_json>",
        "",
        "Recommend the pit strategy for the rest of the race.",
    ]
    return "\n".join(parts)


REPAIR_PROMPT = (
    "Your last message did not contain a valid JSON answer in the required format. "
    "Reply again with only the ```json block."
)

BUDGET_EXHAUSTED_PROMPT = "Tool budget exhausted. Give your final answer now, using only the required ```json block."

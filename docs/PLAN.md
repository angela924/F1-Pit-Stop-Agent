# Project plan (Nov 9 → Dec 15, 2026)

Report and GitHub repo are due **Dec 15**. The presentation date comes from the signup sheet — put it in the
table below as soon as it is known and move the "slides" milestone accordingly.

## Timeline

| Week | Dates | Milestone | Done when |
|------|-------|-----------|-----------|
| 1 | Nov 9–15 | Real data + simulator validation; first real LLM calls | Main race fixed: **2024 Bahrain** (FIA log: 0 % rain, no SC/VSC/red, all finished). `fetch` it and confirm SOFT/HARD only, stint lengths, yellow laps; `validate` results look sane; pilot replay (3 drivers, every 3 laps) with the real LLM; traces read; candidate second race checked with `fetch` |
| 2 | Nov 16–22 | Main experiment | Prompt frozen; full replay on the main circuit (≥ 10 drivers, ideally 2–3 seasons); ablations queued |
| 3 | Nov 23–29 | Ablations, closed loop, generalisation | `direct_state_only`, `agent_optimizer_tool`, tool budget, linear vs quadratic; closed loop incl. `--deg-scale`; second circuit (COTA) if budget allows |
| 4 | Nov 30–Dec 6 | Analysis + presentation | Summary tables, stats with CIs, 3–4 case studies from `traces.jsonl`, error taxonomy; slides drafted; demo rehearsed |
| 5 | Dec 7–15 | Report + repo | Report written; repo cleaned; fresh-clone reproduction test (`pip install -e .`, `pytest`, one replay); tag a release |

Freeze the prompt before the main experiment. Any later prompt change means rerunning every LLM condition.

## Suggested split (3 people — assign names)

| Area | Owner | Work |
|------|-------|------|
| Data & simulator | A | race selection, `fetch`/`validate`, tyre-model choices (fuel effect, linear vs quadratic), simulator validation section of the report |
| Agent & prompts | B | provider setup, pilot runs, prompt iteration, tool design ablations, reading traces, error taxonomy |
| Evaluation & delivery | C | running replays/closed loop, stats and figures, demo app, README/tutorial, presentation deck |

Everyone writes their own report section; one person owns the final edit.

## API budget

Cost scales with: drivers × seeds × decision laps × LLM methods × (LLM calls per decision) × tokens per call.
The agent typically makes several calls per decision and its context grows with tool results. Measure it: run the
pilot and read `mean_tokens` and `mean_tool_calls` in `summary.csv`, then size the main run. Levers if it is too
expensive: decisions every 2–3 laps (`evaluation.decision_every_n_laps`), fewer drivers, temperature 0 with one
seed, a cheaper model for ablations, or an open-weight model via `openai_compatible`.

## Rubric checklist

| Component | Weight | Covered by |
|-----------|--------|-----------|
| Proposal relevance | (10 % at risk) | same three methods, metric and scope as the proposal; extras (heuristic, closed loop) are additions, not replacements |
| Presentation — problem & RQs | 10 % | RQ1: does tool access reduce regret vs direct LLM? RQ2: how close does the agent get to the optimizer, at what latency/cost? RQ3: is it more consistent? Hypotheses + scope from `docs/DESIGN.md` |
| Presentation — contributions | 10 % | tool-augmented agent with simulator-only tools; exact fast optimizer; provider-agnostic harness; validation protocol |
| Presentation — evaluation | 10 % | regret, consistency, latency; baselines; cluster-bootstrap CIs; ablations; case studies; error analysis |
| Report — structure, research, method, results, writing | 15 % | literature: LLM tool use (ReAct, Toolformer), LLM + optimiser/solver agents, F1 strategy modelling; methodology from this repo; figures from `figures/` |
| Demo — code quality | 15 % | package layout, docstrings, 30 tests, error handling (API failures recorded, tool errors returned to the model) |
| Demo — functionality | 15 % | Streamlit app: state → optimizer table → methods side by side → tool trace |
| GitHub — experiment results | 10 % | `results/<run>/` CSVs + figures committed for the final runs; `f1strat report` regenerates them |
| GitHub — tutorial | 5 % | README sections 1–4 and troubleshooting |

## Open decisions for the team

1. Second race for generalisation (optional): must also be dry and SC-free; verify with `fetch`.
2. Which LLM(s): one strong API model for the main result; optionally an open-weight model as a second point.
3. Whether to add a simple traffic/position term to the objective (would change the proposal's stated objective —
   if you do it, keep remaining race time as the primary metric and report the extension separately).
4. Document TA feedback that shaped the proposal in the report (it counts toward the grade).

## Submission checklist (status Nov 11)

Code is feature-complete for the proposal. What is still missing is **evidence**: real data, real LLM runs,
and the documents built from them. None of these can be produced without running the experiments.

| Deliverable | Weight | Status | To do |
|-------------|--------|--------|-------|
| Proposal | 10 % | done | keep the final work aligned: same three methods, metric and scope |
| Code + tests (demo: code quality) | 15 % | ready: 62 offline tests, 93 % coverage, CI | run the 4 opt-in tests once on a real machine |
| Demo (functionality) | 15 % | ready: Streamlit app tested headless | load the real Bahrain race; rehearse once with the real LLM |
| GitHub: experiment results | 10 % | **missing** | commit `results/<run>/` for the main run + ablations; `report` regenerates them |
| GitHub: tutorial | 5 % | ready (README §1–5, §8) | add the real numbers from `doctor` to README once known |
| Presentation | 30 % | **missing** | problem, RQs, contributions, results with CIs, ablations, case studies, error analysis |
| Final report | 15 % | **missing** | literature review, methodology, results, limitations; document the TA feedback |

Order of work: `doctor --fetch` → opt-in tests → pilot replay → freeze prompt → main replay → ablations and closed
loop → `report --penalty 20` and `--penalty 60` (sensitivity) → figures, case studies → slides and report.

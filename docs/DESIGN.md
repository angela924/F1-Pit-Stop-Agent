# Design decisions and threats to validity

This file records why the system is built the way it is, and what the results can and cannot show.
Much of it belongs in the report's Methodology and Limitations sections.

## 1. What the main metric actually measures

**Regret is measured inside the same simulator the agent uses as a tool, against an optimizer that searches
that simulator exhaustively.** Consequences:

* The agent's best possible score is 0 (it can never beat the optimizer in its own simulator). Regret therefore
  measures how well the LLM *searches and interprets* with a tool, not whether its strategy would win real races.
* A method that reasons well about things the simulator ignores (traffic, undercuts, rivals) can be penalised
  for it. The state contains gaps, but the objective does not reward using them.

Mitigations implemented (report them together with the regret numbers):

| Check | Command | What it shows |
|-------|---------|---------------|
| Lap-time error on held-out drivers vs a no-degradation baseline | `validate` | the model captures real degradation |
| Predicted vs actual remaining time when following the team's real strategy | `validate` | race-level accuracy |
| Model fitted on one year, scored on another (after a level shift) | `validate --other-year` | transfer of degradation shape |
| The team's real strategy scored in the simulator | `replay` (summary footnote) | how far "optimal" is from what teams did |
| Closed loop with model mismatch | `closed-loop --deg-scale 1.2`, synthetic truth | robustness when the model is wrong |

## 2. The agent does not get the optimizer

If `optimize_strategy` were a tool, the agent could copy the reference and the comparison would be trivial.
The main condition exposes only `simulate_strategy`, `compare_strategies` and `tyre_model_info`; the agent has to
decide which candidates to evaluate. `agent_optimizer_tool` is an ablation (a ceiling and a check of
instruction-following / parsing overhead), reported separately.

## 3. A fair direct-LLM baseline

If the direct LLM saw only the race state while the agent could query the tyre model, a gap between them would
mix two effects: *information* and *computation*. The default direct baseline (`direct_llm[state_and_model]`)
therefore receives the same tyre-model summary and stint limits in its prompt. `direct_state_only` removes them.
The difference between the two isolates the value of the numbers; the difference between direct and agent
isolates the value of the tool.

## 4. Scoring plans vs next stops

Methods answer with the full remaining plan. If it is valid, regret uses the full plan (the proposal's metric).
If only the next stop is usable, the rest of the race is filled in optimally (`Optimizer.best_completion`,
exact), which scores the next-stop decision alone. Invalid plans are counted in `valid_rate`, never silently
repaired.

## 5. Open loop vs closed loop

The replay is **open loop**: the race continues as it really happened, whatever the method recommends, and every
decision is scored against the optimum for that state. It is cheap, uses only information available at each lap,
and supports paired comparisons. It cannot show compounding effects of a method's own earlier decisions.

The **closed-loop** mode lets each method drive the car (common random numbers across methods). During
development it exposed a failure mode worth checking in real LLMs: *procrastination under re-planning* — if a
method always places the next stop a fixed fraction into the remaining window, the stop slides later every lap and
the car ends up making a burst of stops in the final laps. Look for this in closed-loop traces.

## 6. Tyre model identification

* Within a stint, race lap and tyre age rise together, so the fuel/track coefficient and linear degradation are
  separated only by variation across stints and drivers. If the fitted fuel effect is implausible
  (outside roughly −0.15…0 s/lap), fix it (`model.fuel_effect=0.06`) and say so.
* For compounds with few, short stints (often SOFT in races), the linear and quadratic terms trade off and the
  individual coefficients are unreliable even when predicted stint times are fine. On the synthetic race, SOFT's
  fitted linear term was 0.018 vs a true 0.075, yet stint-level predictions stayed close. Report predicted
  degradation curves and standard errors (`std_err` in the saved model), not just coefficients; compare
  `degradation: linear` vs `quadratic`.
* Track evolution is absorbed in the lap coefficient. Used tyre sets (age > 1 at stint start) are handled through
  FastF1's `TyreLife`; the simulator assumes new sets for future stops.

## 7. Statistics

Decisions on consecutive laps of one driver are highly correlated; treating them as independent would overstate
significance. `stats.csv` uses a cluster bootstrap over (driver, seed) and a Wilcoxon signed-rank test on
per-cluster means. With *n* clusters the smallest attainable two-sided Wilcoxon p is 2/2ⁿ (0.031 for 6), so use
many drivers and, ideally, several races (e.g. multiple seasons at the main circuit) for power.

Claude Sonnet 5.5 rejects sampling parameters, so `agent.temperature` defaults to `null` and runs are not
deterministic: repeated seeds measure run-to-run variability, which is worth reporting (consistency across
repeated runs, not only across laps). For a model that accepts temperature 0, seeds mostly reproduce the same outputs.

## 8. Consistency metric caveat

Even the optimizer changes its recommendation between laps when two strategies are nearly tied (it flipped the
next compound in ~7 % of consecutive pairs on the synthetic race, with negligible time difference). Interpret
consistency next to regret: frequent flips with low regret are harmless; flips with high regret are not.

## 9. Race choice and data coverage

The main race is the 2024 Bahrain GP: rain risk 0 %, no SC/VSC/red flag, all 20 cars finished, so every driver and
almost every lap is in scope. Coverage limits that follow from the race itself:

* **MEDIUM was not raced**, so it is excluded from the decision space (`model.min_laps_per_compound`). The comparison
  is over SOFT/HARD strategies only; whether the optimum would use the MEDIUM cannot be answered from this race.
* **Stint caps are data-driven** (`max_stint_laps: auto` = longest observed age per compound + 3 laps). A quadratic
  degradation curve fitted on soft stints of about 20 laps says little about 35-lap soft stints, and an optimizer
  would exploit that extrapolation. The cost: caps partly encode what teams chose to do. Report the caps, and
  check sensitivity with a larger `stint_cap_margin`.
* **One race** gives about 20 clusters for the statistics and no evidence about other tracks. A second dry, SC-free
  race (check candidates with `fetch`) is the most useful extension for generalisation.

## 10. Invalid decisions are scored, never dropped

If invalid answers simply had no regret, a method that often breaks the rules could post a *better* mean than one
that always answers validly. On a Bahrain-like test race, a no-tool rule-of-thumb stand-in was valid only 36 % of the
time yet showed a mean regret of 0.00 s before this was fixed. Now every decision is scored (`score_decision`):
valid plan → exact regret; invalid plan with a feasible next stop → that stop plus an optimal completion; otherwise
→ `evaluation.invalid_penalty_s` (default 30 s, about one pit loss plus a margin). The penalty is a modelling choice: always
report `penalised_rate` and `mean_regret_unpenalised_s` next to the mean, and show that the method ranking
holds for at least two penalty values (for example 20 s and 60 s; rerun `f1strat report` after editing the config).

## 11. Provider API details that affect results

Checked against the Claude Sonnet 5.5 migration guide; all are covered by `tests/test_llm_clients.py`:

* sampling parameters (`temperature`, `top_p`) return a 400 error → not sent unless configured, and dropped automatically if rejected;
* adaptive thinking is on by default and counts toward `max_tokens` → default raised to 8000; truncated answers are recorded in `errors`;
* thinking blocks must be passed back unchanged in tool loops → assistant turns are replayed from the API's own blocks;
* forced tool use (`tool_choice` `any` / `tool`) is unsupported → the agent uses `auto`, and `none` for the final answer.

An API failure is a recorded decision failure (penalty), so a misconfigured client would look like a terrible LLM.
Always run `f1strat doctor` with the real provider before an experiment.

## 12. Scope (from the proposal)

Dry races only; no Safety Car, VSC, red flag or weather modelling (such laps are skipped in the replay and excluded
from fitting); no car-to-car interaction in the objective; one car optimised at a time. Live data (OpenF1) is an
optional extension and the main evaluation does not depend on it.

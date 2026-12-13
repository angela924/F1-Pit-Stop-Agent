# Results

The results in the report (`docs/report.pdf`) come from the folders below and the race data in `data/processed/`.
`notebooks/analysis.ipynb` reads only `results/` and `data/processed/`, makes no LLM calls, and writes
`notebooks/tables/*.csv` and `notebooks/figures/*.png`, including the report's Tables 1–7 and Figures 2–4. To
regenerate them, run that notebook top to bottom.

All LLM runs use `gpt-oss:20b` served by Ollama on one RTX 5080 (`configs/local_gptoss.yaml`): low reasoning effort
with an 8,000-token limit unless marked medium (16,000 tokens). "Clear tool errors" means
`agent.informative_tool_errors=true`; in every other run a malformed tool call returns the raw Python error to the agent.

## Which folder backs which result

| Folder | Setting | Size | Used in the report |
|---|---|---|---|
| `validation_fastf1_2024_bahrain` | Tyre-model and simulator checks, incl. the 2023 race | – | Table 1, Section 5 (simulator validation) |
| `models` | Fitted tyre model and pit loss for 2024 Bahrain | – | Table 1, Figure 2 |
| `pilot_gptoss` | Pilot, low effort (ALB, ALO, BOT) | 49 × 4 methods | Not in the report's tables; Table 3 repeats RQ1 without these three drivers |
| `pilot_gptoss_medium` | Pilot, medium effort | 49 × 4 methods | Not in the report's tables |
| `main_gptoss20b` | Main run: all four methods, 20 drivers, 3 seeds, every lap | 2,994 × 4 methods | Tables 2, 3 and 7, Figure 3; its seed-0 laps 3, 6, 9, … give the heuristic and low-effort rows of Tables 5 and 6 |
| `abl_direct_state_only` | Direct LLM without tyre-model numbers | 344 | Tables 5 and 6 |
| `abl_agent_optimizer_tool` | Agent may also call the optimizer | 344 | Tables 5 and 6 |
| `abl_tool_budget2` | Agent with 2 tool calls instead of 8 | 344 | Tables 5 and 6 |
| `abl_linear_degradation` | All methods, linear tyre model | 344 × 4 methods | Section 6.3 (other ablations) |
| `n2_agent_low_informative` | Agent, low effort, clear tool errors | 344 | Tables 5, 6 and 7 |
| `n2_agent_medium_informative` | Agent, medium effort, clear tool errors | 344 | Tables 5, 6 and 7 |
| `n2_direct_medium` | Direct LLM, medium effort | 344 | Tables 5 and 6 |
| `closed_gptoss20b` | Closed loop, low effort, 3 seeds | 19 drivers × 3 seeds | Table 4, Figure 4 |
| `closed_gptoss20b_deg12` | Closed loop, tyres wear 20% faster than modelled | 19 drivers | Table 4 |
| `n2_closed_medium_informative` | Closed loop, agent at medium effort with clear tool errors | 19 drivers | Table 4, Figure 4 |

Runs with 344 decisions use 20 drivers, seed 0 and a decision every 3 laps, so each of their states is also in
`main_gptoss20b` and the comparisons in Table 6 are paired. Closed-loop runs skip HUL (no usable start state).

## Files in a run folder

| File | Contents |
|---|---|
| `config_used.json` | The exact settings of the run |
| `decisions.csv` | One row per method and decision: the plan, its regret, how it was scored, latency, tool calls, tokens |
| `traces.jsonl` | The race state each method saw, every tool call with its result, and the raw model output (used for the case studies and error analysis) |
| `summary.csv`, `stats.csv` | Per-method summary and paired comparisons with cluster-bootstrap CIs (30 s penalty) |
| `summary_penalty20/60.csv`, `stats_penalty20/60.csv`, `figures_penalty20/60/` | The same with a 20 s or 60 s penalty (`main_gptoss20b` only) |
| `agent_diagnosis.csv` | Per agent decision: strategies tried, best one tried, search gap and selection gap (`scripts/diagnose_run.py`) |
| `figures/` | Quick-look plots written by the run itself; the report's figures come from the notebook |
| `closed_loop.csv`, `closed_loop_summary.csv` | Closed-loop runs: one row per method and race (gap to the best race, stops, latency) and the per-method summary |

## Rerunning the experiments

`run_all.sh` produced the main run, the four `abl_*` folders and the two `closed_gptoss20b*` folders;
`run_night2.sh` produced the four `n2_*` folders. The validation folder comes from
`f1strat validate --year 2024 --circuit Bahrain --other-year 2023`, and each pilot's settings are in its
`config_used.json`.

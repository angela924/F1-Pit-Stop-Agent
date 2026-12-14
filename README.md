# Tool-Augmented LLM Agent for F1 Pit-Stop Strategy

COMSE6998-007 (Introduction to LLM-based Generative AI Systems), Fall 2026 — Angela Gao, Xin Meng, Yijun Zhu

Can an LLM make reliable Formula 1 pit-stop decisions (when to pit, which dry compound next) if it can call a
numerical race simulator as a tool? We compare three methods lap by lap on historical dry races:

| # | Method | What it sees | What it does |
|---|--------|--------------|--------------|
| 1 | Direct LLM | race state (+ tyre-model summary) | reasons in text, no tools |
| 2 | Numerical optimizer | race state | exhaustively searches all 0–3-stop strategies in the simulator (**reference**) |
| 3 | Tool-augmented LLM agent | race state + simulator tools | chooses which strategies to simulate, calls the tools, recommends a plan |

Primary metric: **regret** = predicted remaining race time of a method's strategy − the simulator optimum for the
same state. Supporting metrics: recommendation consistency across consecutive laps, and latency.

> **Status (Dec 2026): complete.** The pipeline is implemented and tested (70 offline tests, 93 % line coverage).
> The final experiments use the 2024 Bahrain GP with gpt-oss:20b served locally by Ollama
> (`configs/local_gptoss.yaml`). Results are in `results/` (see `results/README.md`), the analysis is in
> `notebooks/analysis.ipynb`, and the write-up is `docs/report.pdf`. Numbers produced with
> `provider: scripted` come from an offline stand-in, **not an LLM**; never report them as findings.

---

## 1. Installation

Python ≥ 3.10.

```bash
git clone https://github.com/angela924/F1-Pit-Stop-Agent f1-pitstop-agent && cd f1-pitstop-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"                               # or: pip install -r requirements.txt && pip install -e .
pytest                                                 # 70 tests, ~20 s, no network or API key needed
f1strat doctor                                         # environment + pipeline health check
```

Set the key for whichever LLM provider you use:

```bash
export ANTHROPIC_API_KEY=...      # provider: anthropic
export OPENAI_API_KEY=...         # provider: openai
# provider: openai_compatible -> any OpenAI-compatible server (vLLM, Ollama, LM Studio), no key needed
```

## 2. Quick start (offline, 1 minute)

Everything runs on a synthetic race without network or API keys:

```bash
f1strat fit     --source synthetic                       # fit tyre model + pit loss
f1strat optimize --source synthetic --driver D03 --lap 12 # top strategies at one state
f1strat decide  --source synthetic --driver D03 --lap 12  # all methods on one state
f1strat replay  --source synthetic --max-drivers 6 --seeds 0
streamlit run app/streamlit_app.py                        # interactive demo
```

## 3. Real data

**F1 TV login (since 15 Oct 2026).** The F1 timing archive that FastF1 downloads from now needs an F1 TV account
(Access or higher), also for past races. FastF1 ≥ 3.9 (installed by `pip install -e ".[all]"`) can log in.
Log in once before the first download; the token lasts about four days. Never commit the token.

```bash
python -m fastf1 auth f1tv --authenticate     # add --method browser if the password login fails
python -m fastf1 auth f1tv --status
f1strat fetch --year 2024 --circuit Bahrain   # FastF1; first download takes a few minutes, then cached
f1strat fetch --source openf1 --year 2024 --circuit Sakhir    # free cross-check via OpenF1 (no login)
```

After the first download the race is saved to `data/processed/` and every later command reads it from there,
so no login is needed until you fetch another race. OpenF1 uses its own circuit names (`Sakhir` for Bahrain).

`fetch` prints the compounds used, stint lengths, **SC/VSC/red-flag laps**, local-yellow laps, and a warning if wet
tyres or rainfall appear.

**Main race: 2024 Bahrain GP** (57 laps; the default in `configs/default.yaml`). The proposal says "one circuit, such
as Silverstone or COTA"; Bahrain fits the proposal's dry, no-Safety-Car scenario exactly, as the FIA race-control log shows:
rain risk 0 %, no Safety Car, VSC or red flag, only local yellows (lap 1 incident, around lap 9–10), and all 20 cars
finished. Two consequences are handled automatically:

* **Nobody raced the MEDIUM**, so it has no data and is removed from every method's decision space (`fit` says so).
  Strategies are SOFT/HARD only — state this in the report.
* **Local-yellow laps** stay in the replay (racing continues) but are excluded from model fitting.
  SC/VSC/red laps would be skipped entirely.

## 4. Experiments

```bash
# 0. Validate the simulator first (the optimizer is only a meaningful reference if this is decent)
f1strat validate --year 2024 --circuit Bahrain --other-year 2023

# 1. Pilot: a few drivers, decisions every 3 laps — check cost/latency and read the traces
f1strat replay --year 2024 --circuit Bahrain --provider anthropic --model claude-sonnet-5-5 \
    --max-drivers 3 --seeds 0 --set evaluation.decision_every_n_laps=3

# 2. Main experiment
f1strat replay --year 2024 --circuit Bahrain --provider anthropic --model claude-sonnet-5-5 \
    --methods optimizer heuristic direct agent --seeds 0 1 2 --run main_bahrain_2024

# 3. Ablations
f1strat replay ... --methods direct_state_only           # direct LLM without the tyre-model numbers
f1strat replay ... --methods agent_optimizer_tool        # agent may call the optimizer (sanity ceiling)
f1strat replay ... --set agent.max_tool_calls=2          # tool budget
f1strat replay ... --set model.degradation=linear        # simpler simulator

# 4. Closed loop: the method's own decisions drive the race
f1strat closed-loop --year 2024 --circuit Bahrain --provider anthropic --model claude-sonnet-5-5 --every 3
f1strat closed-loop ... --deg-scale 1.2                  # tyres degrade 20 % faster than the model believes

# Recompute tables/figures for a finished run
f1strat report results/main_bahrain_2024
```

Each run directory contains `decisions.csv` (one row per method × decision), `traces.jsonl` (full prompts,
tool calls and raw answers — use these for case studies and error analysis), `summary.csv`, `stats.csv`
(paired comparisons with cluster-bootstrap CIs) and `figures/`.

Any config value can be overridden with `--set key.path=value`; see `configs/default.yaml`.

### Reproducing the reported results

The results in `docs/report.pdf` come from two scripts using the local model (start Ollama first, see Section 6):

```bash
bash run_all.sh       # main run, four ablations, closed loop  (~11.5 h on one RTX 5080; log: run_all.log)
bash run_night2.sh    # the n2_* runs: clear tool errors, medium reasoning effort  (~11.5 h)
```

Then run `notebooks/analysis.ipynb` top to bottom (no LLM calls) to regenerate the report's tables and figures.
`results/README.md` lists which folder backs which table or figure.

## 5. Testing — is everything working?

Test in this order. Each layer assumes the previous one passed.

| # | Command | Needs | Time / cost | Shows |
|---|---------|-------|-------------|-------|
| 1 | `pytest` | nothing | ~20 s, free | all code paths work (70 tests; 4 opt-in tests skipped) |
| 2 | `f1strat doctor --fetch --skip-llm` | internet | ~3 min first time, free | race downloads, fits the scope, model and simulator are plausible on real laps |
| 3 | `F1STRAT_NETWORK=1 pytest -m network` | internet | ~10 s after step 2 | real race matches published facts (57 laps, 20 finishers, no SC, dry) |
| 4 | `f1strat doctor --provider anthropic --model claude-sonnet-5-5` | API key | ~1 min, a few cents | the LLM answers in the right format and the agent actually calls tools |
| 5 | `F1STRAT_LLM_PROVIDER=anthropic F1STRAT_LLM_MODEL=claude-sonnet-5-5 pytest -m llm` | API key | ~1 min, a few cents | same, as a test |
| 6 | pilot `replay` (see §4) + read `traces.jsonl` | API key | minutes, measured | real cost per decision, failure modes |
| 7 | `streamlit run app/streamlit_app.py` | — | manual | demo works end to end |

`doctor` prints one line per check (`ok` / `warn` / `FAIL`) with the reason and exits with code 1 if anything failed.
Set `F1STRAT_DEBUG=1` to print full tracebacks.

What the offline tests cover:

| File | Covers |
|------|--------|
| `test_model.py` | tyre-model fit recovers known parameters; closed-form stint sums; cleaning; pit-loss estimate |
| `test_sim.py` | rules (two compounds, pit window, stint caps); simulator = lap-by-lap sum; optimizer = brute force; no completion beats the optimum |
| `test_agent.py` | answer parsing; tool errors returned to the model; tool budget enforced; API failures recorded, not raised |
| `test_llm_clients.py` | exact requests sent to Claude / OpenAI (fake SDKs): no `temperature` by default, thinking blocks replayed unchanged, parameter fallbacks, truncation detection, retries only on transient errors |
| `test_loaders.py` | FastF1 and OpenF1 conversion (fake APIs in their real formats), download-failure message, SC/VSC periods |
| `test_evaluation.py` | no future information in the state; replay + metrics; invalid decisions are never free; statistics; closed loop; validation |
| `test_bahrain_like.py` | SOFT/HARD-only race: unused compound removed, data-driven stint caps, yellow laps kept |
| `test_cli.py` | every CLI command end to end, output files, figures, `report --penalty` |
| `test_doctor.py` | every `doctor` check, with a cached race and a fake Claude |
| `test_app.py` | Streamlit demo runs headless: all methods, error box for an unavailable race |
| `test_real_data.py` | opt-in: real Bahrain 2024 and a real LLM |

## 6. Running the LLM locally (e.g. RTX 5080, 16 GB)

Everything except the LLM already runs locally on the CPU. To run the LLM on your own GPU too, serve an open-weight
model with [Ollama](https://ollama.com) and point the `openai_compatible` provider at it. It's free, so you can run the
full race with several seeds; the model will usually be weaker than a frontier API model.

**Use a context window of at least 16,384 tokens.** Below 24 GB of VRAM Ollama defaults to 4,096, and an agent
decision needs about 1,500 tokens to start plus about 900 per `compare_strategies` call (around 10k at the 8-call
budget, plus reasoning). Prompts over the limit are cut silently, and the model then looks bad for the wrong reason.
`doctor` checks this.

```bash
# Terminal 1 (inside WSL): install once, then start the server with a 16k context
curl -fsSL https://ollama.com/install.sh | sh
nvidia-smi                                   # the RTX 5080 must be listed (Windows NVIDIA driver provides WSL CUDA)
sudo systemctl stop ollama 2>/dev/null       # the installer may auto-start a copy with the default 4k context
OLLAMA_CONTEXT_LENGTH=16384 ollama serve

# Terminal 2: download the model, then check it (main local model: gpt-oss:20b, configs/local_gptoss.yaml)
ollama pull gpt-oss:20b                      # never a "-cloud" tag: those run on Ollama's servers
f1strat doctor --config configs/local_gptoss.yaml
ollama ps                                    # PROCESSOR must say 100% GPU; CONTEXT should be 16384
```

gpt-oss:20b (OpenAI open-weight, 21B MoE / 3.6B active, MXFP4, ~14 GB download) needs close to the full 16 GB at a
16k context. If `ollama ps` shows a CPU/GPU split, close GPU-heavy Windows apps (games, video) and check
`nvidia-smi`. `configs/local.yaml` (qwen3:14b) is kept only as an alternative.

```bash
# Pilot (time it), then the main run with the local model
time f1strat replay --config configs/local_gptoss.yaml --max-drivers 3 --seeds 0 \
    --set evaluation.decision_every_n_laps=3 --run pilot_gptoss --yes
f1strat replay --config configs/local_gptoss.yaml --methods optimizer heuristic direct agent \
    --seeds 0 1 2 --run main_gptoss20b --yes
```

If `ollama ps` shows a CPU/GPU split, the model plus context does not fit in VRAM. Use a smaller model or quantisation
instead of a smaller context. Add the provider settings to your own config file so you don't have to retype them:

```yaml
# configs/local.yaml   ->  f1strat replay --config configs/local.yaml ...
agent:
  provider: openai_compatible
  model: qwen3:14b
  base_url: http://localhost:11434/v1
```

Notes: Ollama ignores `tool_choice`, so the client withdraws the tools on the agent's final turn. Local runs take
noticeably longer per decision than API calls. Time a pilot before the full race and use
`evaluation.decision_every_n_laps` if needed. Report which model, quantisation and context length you used.

## 7. Repository layout

```
configs/default.yaml        all experiment settings
src/f1strat/
  data/                     FastF1 + OpenF1 loaders, synthetic generator, cleaning, pit-loss estimate
  model/tyre_model.py       lap-time model: compound pace + degradation + fuel/track effect + driver offset
  sim/                      RaceState, strategy rules, simulator, exhaustive optimizer
  agent/                    provider-agnostic LLM clients, tools, prompts, parsing, agent loop
  baselines/                direct LLM, optimizer policy, rule-of-thumb heuristic
  evaluation/               replay, closed loop, metrics, statistics, validation, figures
  cli.py                    `f1strat` command
scripts/                    diagnose_run.py: per-decision search/selection gaps for agent runs
results/                    all experiment outputs; results/README.md maps them to the report
notebooks/                  analysis.ipynb -> report tables (tables/) and figures (figures/)
data/README.md              data access (F1 TV login, OpenF1 alternative) and preprocessing
app/streamlit_app.py        demo
src/f1strat/doctor.py       `f1strat doctor` health check
tests/                      unit, integration and opt-in real-data / real-LLM tests
docs/DESIGN.md              design decisions, threats to validity
docs/PLAN.md                timeline to Dec 15, task split, deliverable checklist
docs/report.pdf             final report
docs/TA_feedback.md         TA feedback and how we addressed it
```

## 8. How the pieces fit

1. **State.** At the end of lap *L* the method receives a `RaceState` built only from laps ≤ *L*: lap, laps
   remaining, compound, tyre age, recent lap times, gaps, pit loss, compounds used and available.
2. **Tyre model.** OLS fit on clean green laps:
   `lap_time = base[c] + driver[d] + k·lap + lin[c]·age + quad[c]·age²`.
3. **Simulator.** Sums predicted lap times (closed form per stint) + pit loss per stop, calibrated to the car by
   its recent laps. Enforces the two-dry-compound rule and maximum stint lengths.
4. **Optimizer.** Enumerates every valid 0–3-stop strategy (~5×10⁵ candidates in ~0.03 s).
5. **Agent.** Gets `simulate_strategy`, `compare_strategies` and `tyre_model_info` — not the optimizer — and a
   tool budget (default 8 calls), then answers in a fixed JSON format.

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| FastF1 download fails / hangs | check internet; delete `data/cache/` and retry; try `--source openf1` |
| `agent.model must be set` | pass `--model ...` with a real provider |
| `401` / auth errors in `errors` column | API key env var missing or wrong; failures are recorded per decision, not raised |
| Fitted fuel effect positive or < −0.15 s/lap | poorly identified; refit with `--set model.fuel_effect=0.06` |
| Many invalid plans from an LLM | read `traces.jsonl`; usually stint limits or the two-compound rule |
| Run interrupted | `decisions.csv` is checkpointed after every driver; rerun the remaining drivers with `--drivers` |
| Every LLM decision fails with `400 ... temperature` | the model rejects sampling parameters: keep `agent.temperature: null` (default) |
| `output truncated at max_tokens` in `errors` | thinking uses part of the budget: `--set agent.max_tokens=16000` |
| `doctor`: "agent answered without simulating" | the model ignored the tools; check the tool trace in `traces.jsonl` and the system prompt |
| Local model: `doctor` says the context window is too small | restart with `OLLAMA_CONTEXT_LENGTH=16384 ollama serve` |
| Local model: "Connection error" | the server isn't running: start `ollama serve` in another terminal |
| FastF1 "could not download timing data" / `401` | log in: `python -m fastf1 auth f1tv --authenticate` (token expires after ~4 days); also check network, FastF1 needs `livetiming.formula1.com` |
| Streamlit "Could not load the race" | run `f1strat fetch` for that race first, or choose `synthetic` |

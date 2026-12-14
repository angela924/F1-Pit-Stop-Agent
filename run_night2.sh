#!/usr/bin/env bash
# Night 2 (Dec 3-4). Why is the agent far from the optimum, and does tool access still help when both LLMs
# reason more? Steps are ordered by priority: if you must stop early, the finished steps are still usable.
# All runs: 20 drivers, seed 0, decide every 3 laps (laps 3, 6, 9, ... = a subset of main_gptoss20b seed 0,
# so every result pairs exactly with the main run). Needs Ollama with a 32k context:
#   OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 ollama serve
# Usage:  bash run_night2.sh 2>&1 | tee run_night2.log        (~11 h in total)
set -u
CFG="${CFG:---config configs/local_gptoss.yaml}"
E3="--set evaluation.decision_every_n_laps=3"
MED="--set agent.extra_params.reasoning_effort=medium --set agent.max_tokens=16000"
INF="--set agent.informative_tool_errors=true"
step() { echo; echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! step failed: $*"; }

# 1. agent, low effort, informative tool errors (~0.5 h)   vs main run: effect of the tool interface
step f1strat replay $CFG --yes $E3 $INF --methods agent --seeds 0 --run n2_agent_low_informative
# 2. agent, medium effort, informative tool errors (~2.6 h) vs step 1: effect of reasoning effort
step f1strat replay $CFG --yes $E3 $MED $INF --methods agent --seeds 0 --run n2_agent_medium_informative
step python scripts/diagnose_run.py results/n2_agent_low_informative
step python scripts/diagnose_run.py results/n2_agent_medium_informative
# 3. closed loop with the best agent setting (~3 h): does it still make extra pit stops?
step f1strat closed-loop $CFG $MED $INF --every 3 --seeds 0 --methods optimizer heuristic agent \
     --run n2_closed_medium_informative
# 4. direct LLM, medium effort (~5 h)                       vs step 2: does tool access help at equal effort?
step f1strat replay $CFG --yes $E3 $MED --methods direct --seeds 0 --run n2_direct_medium
step python scripts/diagnose_run.py results/n2_direct_medium
echo; echo "=== $(date '+%F %T') all done"

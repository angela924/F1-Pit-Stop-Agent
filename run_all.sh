#!/usr/bin/env bash
# Runs the whole experiment plan unattended with the local gpt-oss:20b (reasoning effort low).
# Needs: Ollama running in another terminal:  OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 ollama serve
# Usage:  bash run_all.sh            (log: run_all.log)
# Each step writes results/<run>/ ; decisions are checkpointed after every driver.
set -u
CFG="${CFG:---config configs/local_gptoss.yaml}"
E3="--set evaluation.decision_every_n_laps=3"
MAIN_EVERY="${MAIN_EVERY:-1}"   # MAIN_EVERY=3 bash run_all.sh  -> main run ~2.3 h instead of ~7 h
step() { echo; echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! step failed: $*"; }

# 1. Main experiment: 20 drivers x 3 seeds, a decision every MAIN_EVERY laps (~7 h every lap, ~2.3 h every 3)
step f1strat replay $CFG --yes --set evaluation.decision_every_n_laps=$MAIN_EVERY --methods optimizer heuristic direct agent --seeds 0 1 2 --run main_gptoss20b
step f1strat report results/main_gptoss20b --penalty 20
step f1strat report results/main_gptoss20b --penalty 60

# 2. Ablations: 20 drivers x 1 seed, every 3 laps (~2 h total)
step f1strat replay $CFG --yes $E3 --methods direct_state_only --seeds 0 --run abl_direct_state_only
step f1strat replay $CFG --yes $E3 --methods agent_optimizer_tool --seeds 0 --run abl_agent_optimizer_tool
step f1strat replay $CFG --yes $E3 --methods agent --seeds 0 --set agent.max_tool_calls=2 --run abl_tool_budget2
step f1strat replay $CFG --yes $E3 --methods optimizer heuristic direct agent --seeds 0 \
     --set model.degradation=linear --run abl_linear_degradation

# 3. Closed loop: the method's own decisions drive the race (~2 h)
step f1strat closed-loop $CFG --every 3 --seeds 0 1 2 --run closed_gptoss20b
step f1strat closed-loop $CFG --every 3 --seeds 0 --deg-scale 1.2 --run closed_gptoss20b_deg12

# 4. Error analysis
step python scripts/diagnose_run.py results/main_gptoss20b
echo; echo "=== $(date '+%F %T') all done"

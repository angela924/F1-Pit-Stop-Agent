"""f1strat — tool-augmented LLM agent for F1 pit-stop strategy.

Package layout
--------------
config        experiment configuration (YAML + overrides)
data          historical data loading (FastF1 / OpenF1) and a synthetic generator
model         tyre-degradation model and pit-loss estimation
sim           race state, strategy representation, simulator, optimizer
agent         provider-agnostic LLM clients, tools, tool-augmented agent
baselines     direct-LLM, numerical optimizer and heuristic policies
evaluation    lap-by-lap replay, closed-loop races, metrics and statistics
"""

__version__ = "0.1.0"

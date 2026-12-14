"""Error analysis for a replay run: why are the LLM methods far from the optimum?

Usage:  python scripts/diagnose_run.py results/<run>

For the tool-augmented agent it splits each decision's regret into
  search gap    = best strategy the agent actually simulated  - optimum
  selection gap = strategy it finally chose                    - best it simulated
A large search gap means it never tried the good strategies; a large selection gap means it tried them
but answered with something else. For both LLM methods it also lists the most common rule violations.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def _times(result) -> list[tuple[float, int, str]]:
    """(predicted time, n_stops, description) for every valid strategy in one tool result."""
    items = result.get("results", [result]) if isinstance(result, dict) else []
    out = []
    for r in items:
        if isinstance(r, dict) and r.get("valid") and r.get("predicted_remaining_time_s") is not None:
            out.append((float(r["predicted_remaining_time_s"]), int(r.get("n_stops", -1)), str(r.get("description", ""))))
    return out


def main(run_dir: str) -> None:
    run = Path(run_dir)
    dec = pd.read_csv(run / "decisions.csv", keep_default_na=True)
    agent_rows = []
    for line in open(run / "traces.jsonl"):
        t = json.loads(line)
        if t["decision"]["method"] != "llm_agent":
            continue
        tried = []
        for call in t.get("tool_trace") or []:
            res = call.get("result")
            if isinstance(res, str):
                try:
                    res = json.loads(res)
                except json.JSONDecodeError:
                    res = None
            tried += _times(res or {})
        agent_rows.append({"driver": t["driver"], "lap": t["lap"], "seed": t["seed"],
                           "n_tried": len(tried),
                           "best_tried": min((x[0] for x in tried), default=np.nan),
                           "tried_stop_counts": Counter(x[1] for x in tried),
                           "tools": [c.get("tool") for c in t.get("tool_trace") or []]})
    if agent_rows:
        _agent_section(dec, pd.DataFrame(agent_rows), run)
    _error_section(dec)


def _agent_section(dec: pd.DataFrame, a: pd.DataFrame, run: Path) -> None:
    d = dec[dec["method"] == "llm_agent"].merge(a, on=["driver", "lap", "seed"], how="left")
    d["search_gap_s"] = d["best_tried"] - d["best_time"]
    d["selection_gap_s"] = d["pred_time_plan"] - d["best_tried"]

    print(f"== llm_agent: {len(d)} decisions ==")
    print(f"no valid strategy simulated at all:     {np.mean(d['n_tried'].fillna(0) == 0):.1%}")
    print(f"mean valid strategies simulated:        {d['n_tried'].mean():.1f}")
    print(f"search gap (best tried - optimum):      mean {d['search_gap_s'].mean():.2f}s, "
          f"median {d['search_gap_s'].median():.2f}s")
    sel = d["selection_gap_s"].dropna()
    print(f"selection gap (chosen - best tried):    mean {sel.mean():.2f}s, median {sel.median():.2f}s, "
          f"chose best tried (<0.05s) {np.mean(sel.abs() < 0.05):.1%} of {len(sel)} valid plans")
    opt_stops = dec[dec["method"] == "optimizer"]["n_stops_plan"].value_counts().sort_index().to_dict()
    print(f"optimizer plan stop counts:             {opt_stops}")
    tried = Counter()
    for c in d["tried_stop_counts"].dropna():
        tried.update(c)
    print(f"stop counts among simulated strategies: {dict(sorted(tried.items()))}")
    print(f"agent plan stop counts:                 {d['n_stops_plan'].value_counts().sort_index().to_dict()}")
    print(f"tool calls per decision:                {d['tools'].dropna().map(len).value_counts().sort_index().to_dict()}")
    out = run / "agent_diagnosis.csv"
    d.drop(columns=["tried_stop_counts", "tools"]).to_csv(out, index=False)
    print(f"Wrote {out}")


def _error_section(dec: pd.DataFrame) -> None:
    for m in sorted(x for x in dec["method"].unique() if x.startswith(("llm_agent", "direct_llm"))):
        x = dec[dec["method"] == m]
        if not len(x):
            continue
        print(f"\n== {m}: scoring {x['scoring'].value_counts().to_dict()} ==")
        errs = Counter()
        for s in x["plan_errors"].dropna():
            for e in str(s).split("; "):
                if e:
                    errs[e.split(":")[0][:90]] += 1
        for e, n in errs.most_common(6):
            print(f"  {n:3d}  plan error: {e}")
        oth = Counter()
        for s in x["errors"].dropna():
            for e in str(s).split("; "):
                if e:
                    oth[e[:90]] += 1
        for e, n in oth.most_common(4):
            print(f"  {n:3d}  error: {e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/pilot_gptoss")

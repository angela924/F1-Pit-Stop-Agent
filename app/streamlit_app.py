"""Interactive demo: pick a race, driver and lap; compare the three decision methods.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from f1strat.config import load_config
from f1strat.data.cleaning import clean_race_drivers
from f1strat.evaluation.replay import actual_future_strategy, build_state
from f1strat.pipeline import build_environment, make_policies
from f1strat.sim.strategy import describe

st.set_page_config(page_title="F1 Pit-Stop Agent", layout="wide")
st.title("Tool-augmented LLM agent for F1 pit-stop strategy")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Race")
    source = st.selectbox("Data source", ["synthetic", "fastf1", "openf1"],
                          help="fastf1/openf1 need network access the first time; afterwards the processed cache is used.")
    year = st.number_input("Year", 2018, 2026, 2024, disabled=source == "synthetic")
    circuit = st.text_input("Circuit", "Silverstone", disabled=source == "synthetic")
    st.header("LLM")
    provider = st.selectbox("Provider", ["scripted", "anthropic", "openai", "openai_compatible"],
                            help="'scripted' is an offline stand-in, not an LLM. Real providers read ANTHROPIC_API_KEY / OPENAI_API_KEY.")
    model_name = st.text_input("Model", "" if provider == "scripted" else "claude-sonnet-5-5")
    base_url = st.text_input("Base URL (openai_compatible)", "http://localhost:8000/v1") if provider == "openai_compatible" else None
    methods = st.multiselect("Methods", ["optimizer", "heuristic", "direct", "agent", "agent_optimizer_tool"],
                             default=["optimizer", "heuristic", "direct", "agent"])


@st.cache_resource(show_spinner="Loading race and fitting the tyre model…")
def get_env(source: str, year: int, circuit: str):
    cfg = load_config(overrides={"data.source": source, "race.year": int(year), "race.circuit": circuit})
    return build_environment(cfg)


try:
    env = get_env(source, year, circuit)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the race: {exc}")
    st.stop()

env.cfg["agent"].update({"provider": provider, "model": model_name or None, "base_url": base_url})
drivers = clean_race_drivers(env.laps, env.meta)

c1, c2 = st.columns([1, 3])
with c1:
    driver = st.selectbox("Driver", drivers)
    lap = st.slider("Decision lap (end of lap)", 2, env.total_laps - 2, min(12, env.total_laps - 2))
state = build_state(env.laps, driver, lap, env.total_laps, env.pit_loss, env.available_compounds,
                    env.meta.get("event_name"))
with c2:
    if state is None:
        st.warning("No decision at this lap (the driver pits at the end of it, is on wet tyres, or data is missing).")
        st.stop()
    st.code(state.to_prompt(), language=None)

# ---------------------------------------------------------------- model + optimizer
left, right = st.columns(2)
with left:
    st.subheader("Fitted tyre model")
    m = env.model
    ages = list(range(1, 41))
    ref = min(m.base.values())
    deg = pd.DataFrame({c: [m.base[c] - ref + m.lin[c] * a + m.quad[c] * a * a for a in ages]
                        for c in m.base}, index=pd.Index(ages, name="tyre age"))
    st.line_chart(deg, height=260)
    st.caption(f"Residual sd {m.residual_sd:.2f}s · R² {m.r2:.3f} · fuel/track {m.lap_coef:+.3f}s/lap · "
               f"pit loss {env.pit_loss:.1f}s")
with right:
    st.subheader("Optimizer top 10 (reference)")
    top = env.optimizer.optimize(state, top_k=10)
    best_t = top[0].total_time
    st.dataframe(pd.DataFrame([{"strategy": describe(c.strategy), "remaining time (s)": round(c.total_time, 2),
                                "gap (s)": round(c.total_time - best_t, 2)} for c in top]),
                 hide_index=True, width="stretch")
    actual = actual_future_strategy(env.laps, driver, lap)
    st.caption(f"What the team actually did next: {describe(actual)}")

# ---------------------------------------------------------------- run methods
st.subheader("Compare methods")
if st.button("Run selected methods", type="primary"):
    try:
        policies = make_policies(env, methods)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not create the LLM client: {exc}")
        st.stop()
    rows, traces, laps_plot = [], {}, {}
    for pol in policies:
        with st.spinner(f"Running {pol.name}…"):
            dec = pol.decide(state)
        regret, valid = None, None
        if dec.plan is not None:
            r = env.simulator.simulate(state, dec.plan)
            valid = r.valid
            regret = round(r.total_time - best_t, 2) if r.valid else None
            if r.valid:
                laps_plot[pol.name] = [x["lap_time"] + x["pit_loss"] for x in env.simulator.lap_by_lap(state, dec.plan)]
        rows.append({"method": pol.name, "plan": describe(dec.plan) if dec.plan is not None else "(parse failed)",
                     "valid": valid, "regret (s)": regret, "latency (s)": round(dec.latency_s, 3),
                     "tool calls": dec.n_tool_calls, "strategies simulated": dec.n_strategies_evaluated,
                     "tokens": dec.input_tokens + dec.output_tokens, "rationale": dec.rationale,
                     "errors": "; ".join(dec.errors)})
        traces[pol.name] = dec
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if laps_plot:
        idx = pd.Index(range(state.current_lap + 1, state.total_laps + 1), name="lap")
        st.caption("Predicted lap time incl. pit loss, per method")
        st.line_chart(pd.DataFrame(laps_plot, index=idx), height=260)
    for name, dec in traces.items():
        if dec.trace or dec.raw_text:
            with st.expander(f"{name}: tool calls and raw answer"):
                for i, t in enumerate(dec.trace, 1):
                    st.markdown(f"**{i}. `{t['tool']}`**")
                    st.code(json.dumps(t["arguments"], indent=1)[:2000], language="json")
                    st.code(json.dumps(t["result"], indent=1)[:3000], language="json")
                st.markdown("**Final answer**")
                st.code(dec.raw_text[:4000], language=None)
if provider == "scripted":
    st.info("Provider 'scripted' is a deterministic offline stand-in used for testing. Its outputs are not LLM results.")

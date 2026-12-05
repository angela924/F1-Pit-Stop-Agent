"""``f1strat doctor`` — one command that checks the whole system and says what is wrong.

Levels (each runs only if the previous ones could):

1. environment  Python version, required and optional packages, API key for the configured provider
2. core         offline pipeline on a synthetic race: fit, simulate, optimize, scripted agent, scoring
3. data         the configured real race: loads (cache or ``--fetch``), fits the scope, model is plausible
4. llm          one direct-LLM and one agent decision with the configured provider (costs a few cents)

Every check prints PASS / WARN / FAIL with a reason; the exit code is 1 if anything FAILs.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import time
import traceback
import warnings
from dataclasses import dataclass

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
SDK = {"anthropic": "anthropic", "openai": "openai", "openai_compatible": "openai"}


@dataclass
class Check:
    level: str
    name: str
    status: str
    detail: str = ""


class Doctor:
    def __init__(self, cfg: dict, fetch: bool = False, skip_llm: bool = False) -> None:
        self.cfg = cfg
        self.fetch = fetch
        self.skip_llm = skip_llm
        self.results: list[Check] = []

    def add(self, level, name, status, detail=""):
        self.results.append(Check(level, name, status, detail))
        mark = {"PASS": "  ok ", "WARN": " warn", "FAIL": " FAIL", "SKIP": " skip"}[status]
        print(f"[{mark}] {level:<11} {name:<38} {detail}", flush=True)

    def guard(self, level, name, fn):
        """Run ``fn`` -> (status, detail); an exception is a FAIL with its message."""
        try:
            status, detail = fn()
        except Exception as exc:  # noqa: BLE001
            status, detail = FAIL, f"{type(exc).__name__}: {exc}"
            if os.environ.get("F1STRAT_DEBUG"):
                traceback.print_exc()
        self.add(level, name, status, detail)
        return status

    # ------------------------------------------------------------------ 1. environment
    def environment(self) -> bool:
        ok = sys.version_info >= (3, 10)
        self.add("environment", "python >= 3.10", PASS if ok else FAIL, sys.version.split()[0])
        for mod in ("numpy", "pandas", "scipy", "matplotlib", "yaml", "requests"):
            self.guard("environment", f"import {mod}",
                       lambda m=mod: (PASS, getattr(importlib.import_module(m), "__version__", "")))
        provider = self.cfg["agent"]["provider"]
        source = self.cfg["data"]["source"]
        optional = {"fastf1": source == "fastf1", "streamlit": False,
                    "anthropic": provider == "anthropic", "openai": provider in ("openai", "openai_compatible")}
        for mod, needed in optional.items():
            try:
                v = getattr(importlib.import_module(mod), "__version__", "")
                self.add("environment", f"import {mod}", PASS, v)
            except ImportError:
                self.add("environment", f"import {mod}", FAIL if needed else WARN,
                         f"pip install {mod}" + ("  (needed by your config)" if needed else "  (optional)"))
        if provider == "scripted":
            self.add("environment", "LLM provider", WARN,
                     "provider=scripted (offline stand-in, NOT an LLM). Use --provider/--model for real runs")
        else:
            if not self.cfg["agent"].get("model"):
                self.add("environment", "agent.model set", FAIL, "pass --model, e.g. claude-sonnet-5-5")
            env = KEY_ENV.get(provider)
            if env:
                self.add("environment", f"{env} set", PASS if os.environ.get(env) else FAIL,
                         "" if os.environ.get(env) else f"export {env}=...")
        return not any(c.status == FAIL for c in self.results if c.level == "environment"
                       and c.name.startswith("import ") and c.name.split()[1] in
                       ("numpy", "pandas", "scipy", "matplotlib", "yaml", "requests"))

    # ------------------------------------------------------------------ 2. core
    def core(self) -> bool:
        from .config import load_config
        from .data.synthetic import generate_race
        from .evaluation.replay import build_state, score_decision
        from .pipeline import build_environment, make_policies

        laps, meta, truth = generate_race(seed=11)
        cfg = load_config(overrides={"data.source": "synthetic"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = build_environment(cfg, laps=laps, meta=meta)

        def fit():
            true, m = truth["model"], env.model
            err = abs(m.stint_time("HARD", 20, 1, 25) - true.stint_time("HARD", 20, 1, 25)) / 25
            return (PASS if err < 0.15 else FAIL), f"stint-time error {err:.3f} s/lap vs ground truth"
        self.guard("core", "tyre model recovers ground truth", fit)

        d = sorted(laps["driver"].unique())[0]
        state = None
        for lap in range(10, 30):
            state = build_state(env.laps, d, lap, env.total_laps, env.pit_loss, env.available_compounds)
            if state is not None:
                break

        def optimize():
            t0 = time.perf_counter()
            best = env.optimizer.best(state)
            dt = time.perf_counter() - t0
            again = env.simulator.simulate(state, best.strategy).total_time
            agree = abs(again - best.total_time) < 1e-6
            n = env.optimizer.count_candidates(state)
            return (PASS if agree else FAIL), f"{n} candidates in {dt:.3f}s; simulator agrees: {agree}"
        self.guard("core", "optimizer exact + consistent", optimize)

        def policies():
            best = env.optimizer.best(state).total_time
            out = []
            for pol in make_policies(env, ["optimizer", "heuristic", "direct", "agent"]):
                dec = pol.decide(state)
                sc = score_decision(dec, state, env.simulator, env.optimizer, best)
                if pol.name == "optimizer" and abs(sc["regret"]) > 1e-6:
                    return FAIL, "optimizer regret != 0"
                out.append(f"{pol.name.split('[')[0]}={sc['regret']:.1f}s")
            return PASS, "regrets: " + ", ".join(out) + "  (scripted stand-in, not LLM)"
        self.guard("core", "all methods decide + score", policies)
        return all(c.status != FAIL for c in self.results if c.level == "core")

    # ------------------------------------------------------------------ 3. data
    def data(self):
        from .data import load_race, race_tag
        from .data.checks import race_issues, race_report
        from .pipeline import build_environment

        cfg = self.cfg
        if cfg["data"]["source"] == "synthetic":
            self.add("data", "real race", SKIP, "data.source=synthetic")
            return None
        tag = race_tag(cfg)
        from pathlib import Path

        cached = (Path(cfg["data"]["processed_dir"]) / f"{tag}_laps.csv").exists()
        if not cached and not self.fetch:
            self.add("data", f"race {tag}", WARN, "not downloaded yet: rerun with --fetch (or run `f1strat fetch`)")
            return None
        t0 = time.perf_counter()
        try:
            laps, meta = load_race(cfg)
        except Exception as exc:  # noqa: BLE001
            self.add("data", f"load {tag}", FAIL, f"{type(exc).__name__}: {exc}")
            return None
        self.add("data", f"load {tag}", PASS, f"{len(laps)} laps in {time.perf_counter() - t0:.1f}s"
                 + (" (cache)" if cached else " (downloaded)"))
        rep = race_report(laps, meta)
        issues = race_issues(rep)
        self.add("data", "race fits scope (dry, no SC/VSC)", WARN if issues else PASS,
                 "; ".join(issues) or f"{rep['total_laps']} laps, {rep['n_usable_drivers']} usable drivers, "
                 f"yellow-only laps {rep['yellow_only_laps'] or 'none'}")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            env = build_environment(cfg, laps=laps, meta=meta)
        dropped = [str(x.message) for x in w if "compounds" in str(x.message)]
        self.add("data", "decision space", PASS,
                 f"{env.available_compounds}; stint caps {env.simulator.max_stint_laps}"
                 + (f"; dropped {env.dropped_compounds}" if dropped else ""))
        m = env.model

        def model():
            lc = m.lap_coef
            ok_fuel = -0.15 < lc < 0.0
            ok_sd = m.residual_sd < 1.0
            ok_deg = all(m.lin[c] * 20 + m.quad[c] * 400 > -0.5 for c in env.available_compounds)
            status = PASS if (ok_fuel and ok_sd and ok_deg) else WARN
            hint = "" if ok_fuel else "  -> try --set model.fuel_effect=0.06"
            return status, (f"fuel/track {lc:+.3f}s/lap, residual sd {m.residual_sd:.2f}s, R2 {m.r2:.2f}, "
                            f"tyres slow down with age: {ok_deg}{hint}")
        self.guard("data", "tyre model plausible", model)

        def pit():
            pl, n = env.pit_loss, env.pit_loss_info.get("n", 0)
            ok = 15 <= pl <= 35 and n >= 5
            return (PASS if ok else WARN), f"{pl:.1f}s from {n} clean stops"
        self.guard("data", "pit loss plausible", pit)

        def remaining():
            from .data.cleaning import clean_race_drivers
            from .evaluation.validation import remaining_time_check

            rt = remaining_time_check(env.laps, clean_race_drivers(env.laps, env.meta), env.simulator,
                                      env.total_laps, env.pit_loss, env.available_compounds, from_laps=(10,))
            if rt.empty:
                return WARN, "no driver had a scorable remaining race from lap 10"
            e = rt["error_per_lap_s"].abs().median()
            return (PASS if e < 0.5 else WARN), (f"median |error| {e:.2f} s/lap over {len(rt)} drivers "
                                                 f"(predicted vs actual remaining time from lap 10)")
        self.guard("data", "simulator vs real race", remaining)
        return env

    # ------------------------------------------------------------------ 4. llm
    def llm(self, env=None):
        provider = self.cfg["agent"]["provider"]
        if self.skip_llm or provider == "scripted":
            self.add("llm", "real LLM call", SKIP, "--skip-llm" if self.skip_llm else "provider=scripted")
            return
        from .agent.llm_clients import make_client
        from .data.cleaning import clean_race_drivers
        from .evaluation.replay import build_state, score_decision
        from .pipeline import make_policies

        if env is None:
            from .config import load_config
            from .data.synthetic import generate_race
            from .pipeline import build_environment

            laps, meta, _ = generate_race(seed=11)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                env = build_environment(load_config(overrides={"data.source": "synthetic"}), laps=laps, meta=meta)
            env.cfg["agent"].update(self.cfg["agent"])
        try:
            client = make_client(self.cfg["agent"])
        except Exception as exc:  # noqa: BLE001
            self.add("llm", "create client", FAIL, f"{type(exc).__name__}: {exc}")
            return
        self.add("llm", "create client", PASS, client.name)
        if provider == "openai_compatible":
            if self.guard("llm", "context window holds ~10k tokens", lambda: self._context_probe(client)) == FAIL:
                return
        d = (clean_race_drivers(env.laps, env.meta) or sorted(env.laps["driver"].unique()))[0]
        state = None
        for lap in range(12, 30):
            state = build_state(env.laps, d, lap, env.total_laps, env.pit_loss, env.available_compounds,
                                env.meta.get("event_name"))
            if state is not None:
                break
        best = env.optimizer.best(state).total_time
        for pol in make_policies(env, ["direct", "agent"], client=client):
            dec = pol.decide(state)
            sc = score_decision(dec, state, env.simulator, env.optimizer, best)
            if not dec.ok:
                err = "; ".join(dec.errors)[:300] or "no parseable answer"
                if provider == "openai_compatible" and "connect" in err.lower():
                    err += f"  -> is the local server running at {self.cfg['agent'].get('base_url')}? (ollama serve)"
                self.add("llm", pol.name, FAIL, err)
                continue
            used_tools = pol.name.startswith("llm_agent")
            status = PASS
            if used_tools and dec.n_tool_calls == 0:
                status = WARN
            detail = (f"{dec.latency_s:.1f}s, {dec.input_tokens + dec.output_tokens} tokens, "
                      f"{dec.n_tool_calls} tool calls, scored as {sc['scoring']}, regret {sc['regret']:.1f}s")
            if status == WARN:
                detail += "  -> agent answered without simulating; check prompt/tool support"
            self.add("llm", pol.name, status, detail)

    @staticmethod
    def _context_probe(client, n_lines: int = 700):
        """Local servers can silently cut long prompts (Ollama: 4k tokens below 24 GB of VRAM).
        Put a code word at the very start of a ~8k-token prompt and ask for it at the end."""
        filler = "\n".join(f"Line {i}: the tyre on lap {i % 57} is still within its window." for i in range(n_lines))
        prompt = ("Remember this code word: ZEBRA-4417.\n\n" + filler +
                  "\n\nWhat was the code word at the very beginning? Reply with the code word only.")
        resp = client.chat("You answer precisely.", [{"role": "user", "content": prompt}], None, None, 2000)
        n_in = resp.usage.get("input_tokens")
        if "4417" in (resp.text or ""):
            return PASS, f"recalled a word from the start of a {n_in or '~10k'}-token prompt"
        return FAIL, (f"the model could not see the start of a long prompt (server counted {n_in} input tokens): "
                      "the context window is too small. Restart the server with OLLAMA_CONTEXT_LENGTH=16384")

    # ------------------------------------------------------------------ run
    def run(self) -> int:
        print("f1strat doctor\n")
        if self.environment():
            if self.core():
                env = self.data()
                self.llm(env)
        n = {s: sum(c.status == s for c in self.results) for s in (PASS, WARN, FAIL, SKIP)}
        print(f"\n{n[PASS]} passed, {n[WARN]} warnings, {n[FAIL]} failed, {n[SKIP]} skipped")
        return 1 if n[FAIL] else 0


def finite(x) -> bool:
    return x is not None and math.isfinite(x)

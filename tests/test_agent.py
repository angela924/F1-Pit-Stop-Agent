import json

from f1strat.agent.agent import ToolAugmentedAgent
from f1strat.agent.llm_clients import AnthropicClient, LLMResponse, OpenAIClient, ScriptedClient, ToolCall
from f1strat.agent.parsing import parse_decision
from f1strat.agent.tools import ToolBox
from f1strat.baselines import DirectLLMPolicy
from f1strat.evaluation.replay import build_state
from f1strat.sim import Stop


def _state(env):
    return build_state(env.laps, env.laps["driver"].iloc[0], 12, env.total_laps, env.pit_loss)


def test_parse_fenced_json_with_comments():
    text = 'Thinking...\n```json\n{"pit_lap": 25, "next_compound": "hard", // c\n "plan": [{"lap": 25, "compound": "HARD"}], "confidence": "high", "rationale": "x"}\n```'
    p = parse_decision(text)
    assert p.ok and p.next_stop == Stop(25, "HARD") and p.plan_complete


def test_parse_no_more_stops_and_mismatch():
    p = parse_decision('{"pit_lap": null, "next_compound": null, "plan": []}')
    assert p.ok and p.next_stop is None and p.plan == ()
    p = parse_decision('{"pit_lap": 20, "next_compound": "SOFT", "plan": [{"lap": 22, "compound": "HARD"}]}')
    assert p.next_stop == Stop(22, "HARD") and p.errors


def test_parse_failure():
    assert not parse_decision("I would pit soon.").ok


def test_toolbox_returns_errors_not_exceptions(env):
    box = ToolBox(env.simulator, env.optimizer, _state(env))
    out = json.loads(box.execute("simulate_strategy", {"stops": [{"lap": 1, "compound": "HARD"}]}))
    assert out["valid"] is False and out["errors"]
    out = json.loads(box.execute("nope", {}))
    assert "error" in out
    out = json.loads(box.execute("compare_strategies", {"strategies": [
        {"stops": [{"lap": 25, "compound": "HARD"}]}, {"stops": [{"lap": 20, "compound": "HARD"}]}]}))
    assert out["n_valid"] == 2 and out["results"][0]["gap_to_best_s"] == 0.0
    assert "optimize_strategy" not in {s["name"] for s in box.specs()}


def test_agent_loop_with_scripted_client(env):
    agent = ToolAugmentedAgent(ScriptedClient(), env.simulator, env.optimizer)
    dec = agent.decide(_state(env))
    assert dec.ok and dec.n_tool_calls == 1 and dec.n_strategies_evaluated > 5
    assert env.simulator.simulate(_state(env), dec.plan).valid


class LoopingClient:
    """Calls a tool forever; the agent must cut it off at the budget and still get an answer."""
    name = "looping"

    def __init__(self):
        self.calls = 0

    def chat(self, system, messages, tools=None, temperature=0.0, max_tokens=1500, tool_choice="auto"):
        self.calls += 1
        if tool_choice == "none":
            return LLMResponse('```json\n{"pit_lap": null, "next_compound": null, "plan": []}\n```')
        return LLMResponse("", [ToolCall(f"c{self.calls}", "tyre_model_info", {})])


def test_agent_respects_tool_budget(env):
    client = LoopingClient()
    agent = ToolAugmentedAgent(client, env.simulator, env.optimizer, max_tool_calls=3)
    dec = agent.decide(_state(env))
    assert dec.n_tool_calls == 3 and dec.ok and client.calls == 4


class BrokenClient:
    name = "broken"

    def chat(self, *a, **k):
        raise RuntimeError("401 unauthorized")


def test_api_failure_is_recorded_not_raised(env):
    dec = ToolAugmentedAgent(BrokenClient(), env.simulator, env.optimizer).decide(_state(env))
    assert not dec.ok and "unauthorized" in dec.errors[0]
    dec = DirectLLMPolicy(BrokenClient(), env.simulator).decide(_state(env))
    assert not dec.ok


def test_message_conversion_anthropic_and_openai():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "checking", "tool_calls": [{"id": "t1", "name": "a", "arguments": {"x": 1}},
                                                                  {"id": "t2", "name": "b", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "a", "content": "{}"},
        {"role": "tool", "tool_call_id": "t2", "name": "b", "content": "{}"},
    ]
    a = AnthropicClient._convert(msgs)
    assert [m["role"] for m in a] == ["user", "assistant", "user"]
    assert [b["type"] for b in a[2]["content"]] == ["tool_result", "tool_result"]
    o = OpenAIClient._convert("sys", msgs)
    assert [m["role"] for m in o] == ["system", "user", "assistant", "tool", "tool"]
    assert json.loads(o[2]["tool_calls"][0]["function"]["arguments"]) == {"x": 1}


# The malformed call gpt-oss:20b made in 21 % of its tool calls in the Dec 3 main run: stops as bare lap numbers.
GPT_OSS_BAD_CALL = {"strategies": [
    {"plan": [{"compound": "HARD", "lap": 25}], "stops": [25]},
    {"name": "ok", "stops": [{"lap": 20, "compound": "HARD"}]},
]}


def test_toolbox_raw_errors_default_unchanged(env):
    """Default (= main experiment): one malformed strategy aborts the whole call with the raw exception."""
    box = ToolBox(env.simulator, env.optimizer, _state(env))
    out = json.loads(box.execute("compare_strategies", GPT_OSS_BAD_CALL))
    assert out == {"error": "TypeError: cannot unpack non-iterable int object"}


def test_toolbox_informative_errors(env):
    box = ToolBox(env.simulator, env.optimizer, _state(env), informative_errors=True)
    out = json.loads(box.execute("compare_strategies", GPT_OSS_BAD_CALL))
    assert out["n_valid"] == 1 and out["n_invalid"] == 1          # the good strategy is still evaluated
    bad = out["results"][-1]
    assert bad["valid"] is False and "strategies[0].stops[0] is 25" in bad["errors"][0]
    assert '{"lap": 18, "compound": "HARD"}' in bad["errors"][0]  # tells the model the expected format
    out = json.loads(box.execute("simulate_strategy", {"stops": [25]}))
    assert out["error"].startswith("invalid arguments: stops[0] is 25")
    out = json.loads(box.execute("simulate_strategy", {"stops": [{"lap": "x", "compound": "HARD"}]}))
    assert "lap must be an integer" in out["error"]
    out = json.loads(box.execute("compare_strategies", {"strategies": "pit on 20"}))
    assert "'strategies' must be a list" in out["error"]
    out = json.loads(box.execute("simulate_strategy", {"stops": []}))   # valid input behaves as before
    assert "predicted_remaining_time_s" in out


def test_informative_errors_reach_the_agent(env):
    from f1strat.pipeline import make_policies
    env.cfg["agent"]["informative_tool_errors"] = True
    try:
        agent = make_policies(env, ["agent"], client=ScriptedClient())[0]
        assert agent.informative_tool_errors is True
    finally:
        env.cfg["agent"]["informative_tool_errors"] = False
    assert make_policies(env, ["agent"], client=ScriptedClient())[0].informative_tool_errors is False

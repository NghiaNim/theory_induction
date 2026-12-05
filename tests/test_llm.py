"""OpenRouter client: request shape, disk cache, budget guard, retries, key loading (stage 5a of the pipeline design).

No network: every test injects a fake transport.
"""
import json

import pytest

from theory_induction.llm import (
    BudgetExceeded, LLMClient, LLMConfig, TransientHTTPError, load_api_key, parse_json_object,
)


class FakeTransport:
    def __init__(self, replies=None, cost=0.01, fail_first=0):
        self.calls = []
        self.replies = list(replies or [])
        self.cost = cost
        self.fail_first = fail_first

    def __call__(self, headers, body):
        self.calls.append((headers, body))
        if self.fail_first:
            self.fail_first -= 1
            raise TransientHTTPError("429 rate limited")
        text = self.replies.pop(0) if self.replies else f"reply {len(self.calls)}"
        usage = {"prompt_tokens": 1000, "completion_tokens": 100}
        if self.cost is not None:
            usage["cost"] = self.cost
        return {"choices": [{"message": {"content": text}}], "usage": usage}


def client(tmp_path, transport, **cfg):
    return LLMClient(LLMConfig(**cfg), "sk-test-key", tmp_path / "cache", transport=transport, sleep=lambda s: None)


def test_request_carries_model_messages_cache_marker_and_key(tmp_path):
    t = FakeTransport(replies=["hello"])
    c = client(tmp_path, t, model="anthropic/claude-sonnet-5.5", temperature=0.3, max_tokens=123)
    assert c.complete("SYSTEM PROMPT", "user text") == "hello"
    headers, body = t.calls[0]
    assert headers["Authorization"] == "Bearer sk-test-key"
    assert body["model"] == "anthropic/claude-sonnet-5.5"
    assert body["temperature"] == 0.3 and body["max_tokens"] == 123
    system, user = body["messages"]
    assert system["role"] == "system" and user == {"role": "user", "content": "user text"}
    assert system["content"][0]["text"] == "SYSTEM PROMPT"
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["usage"] == {"include": True}


def test_disk_cache_answers_repeats_without_calling_or_charging(tmp_path):
    t = FakeTransport(cost=0.5)
    c = client(tmp_path, t)
    first = c.complete("s", "u")
    assert c.complete("s", "u") == first
    assert len(t.calls) == 1 and c.cache_hits == 1 and c.spent_usd == pytest.approx(0.5)
    again = client(tmp_path, t)  # a new process reads the same cache directory
    assert again.complete("s", "u") == first and len(t.calls) == 1
    c.complete("s", "other")
    assert len(t.calls) == 2 and c.calls == 2


def test_budget_guard_stops_before_the_call_that_would_exceed(tmp_path):
    t = FakeTransport(cost=0.6)
    c = client(tmp_path, t, budget_usd=1.0)
    c.complete("s", "1")
    c.complete("s", "2")  # 0.6 spent < 1.0: allowed, now 1.2
    with pytest.raises(BudgetExceeded):
        c.complete("s", "3")
    assert len(t.calls) == 2
    assert c.complete("s", "1") == "reply 1"  # cached answers are still served


def test_cost_falls_back_to_token_prices(tmp_path):
    t = FakeTransport(cost=None)
    c = client(tmp_path, t, in_price_per_m=2.0, out_price_per_m=10.0)
    c.complete("s", "u")
    assert c.spent_usd == pytest.approx(1000 * 2.0 / 1e6 + 100 * 10.0 / 1e6)


def test_transient_errors_are_retried_with_backoff(tmp_path):
    slept = []
    t = FakeTransport(replies=["ok"], fail_first=2)
    c = LLMClient(LLMConfig(), "k", tmp_path / "cache", transport=t, sleep=slept.append)
    assert c.complete("s", "u") == "ok"
    assert slept == [1, 2]
    t2 = FakeTransport(fail_first=99)
    c2 = LLMClient(LLMConfig(max_retries=3), "k", tmp_path / "c2", transport=t2, sleep=lambda s: None)
    with pytest.raises(TransientHTTPError):
        c2.complete("s", "u")
    assert len(t2.calls) == 4  # the first try and three retries


def test_load_api_key_reads_only_that_variable(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("STANFORD_PASSWORD=pw-never\nOPEN_ROUTER_KEY=sk-file-key\nWRDS_PASSWORD=wrds-never\n")
    monkeypatch.delenv("OPEN_ROUTER_KEY", raising=False)
    assert load_api_key(env) == "sk-file-key"
    monkeypatch.setenv("OPEN_ROUTER_KEY", "sk-env-key")
    assert load_api_key(env) == "sk-env-key"
    monkeypatch.delenv("OPEN_ROUTER_KEY")
    env.write_text("WRDS_PASSWORD=wrds-never\n")
    with pytest.raises(KeyError):
        load_api_key(env)


def test_parse_json_object_tolerates_fences_and_prose():
    assert parse_json_object('{"expr": null}') == {"expr": None}
    assert parse_json_object('Sure:\n```json\n{"mechanisms": [{"theory_id": "a", "ladder": ["x"]}]}\n```') == {
        "mechanisms": [{"theory_id": "a", "ladder": ["x"]}]}
    assert parse_json_object('note {"expr": "a - b"} trailing {"x": 1}') == {"expr": "a - b"}
    with pytest.raises(ValueError):
        parse_json_object("no json here")
    json.dumps(parse_json_object('{"a": [1, {"b": "}"}]}'))  # braces inside strings

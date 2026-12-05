"""OpenRouter chat client for the proposer and the binder (paper section 4.5, Appendix C.3; stage 5a of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md).

The paper does not name its LLM; the model, temperature and token cap are replication choices (`LLMConfig`).
Every completion is cached on disk under a hash of the request, so a rerun costs nothing; a budget guard refuses a
new call once the spend reaches the cap; rate limits, server errors and dropped connections are retried with
exponential backoff. The system prompt is marked for prompt caching. HTTP uses only the standard library.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_S = 300.0
Transport = Callable[[dict, dict], dict]


class TransientHTTPError(RuntimeError):
    """A rate limit (429), a server error (5xx) or a connection failure: worth retrying."""


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMConfig:
    model: str = "anthropic/claude-sonnet-5.5"
    temperature: float = 0.3
    max_tokens: int = 4096
    budget_usd: float = 5.0
    max_retries: int = 5
    in_price_per_m: float = 2.0  # USD per million tokens, used only when the response carries no usage.cost
    out_price_per_m: float = 10.0


def _transient(code: int) -> bool:
    return code == 429 or code >= 500


def openrouter_transport(headers: dict, body: dict) -> dict:
    """POST `body` to OpenRouter's chat completions endpoint and return the decoded response."""
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if _transient(e.code):
            raise TransientHTTPError(f"HTTP {e.code}") from e
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {e.read()[:500]!r}") from e
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
        raise TransientHTTPError(f"connection error: {e}") from e
    err = out.get("error") if isinstance(out, dict) else None
    if err:  # an error reported in a 200 response
        code = err.get("code") if isinstance(err, dict) else None
        if isinstance(code, int) and _transient(code):
            raise TransientHTTPError(f"OpenRouter error {code}")
        raise RuntimeError(f"OpenRouter error: {str(err)[:500]}")
    return out


class LLMClient:
    """`complete(system, user)` with a disk cache, a budget guard and retries; counts `calls`, `cache_hits`,
    `spent_usd` (this client's API calls only; a cache hit is free)."""

    def __init__(self, cfg: LLMConfig, api_key: str, cache_dir: str | Path, transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self._api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.transport = transport or openrouter_transport
        self.sleep = sleep
        self.calls = 0
        self.cache_hits = 0
        self.spent_usd = 0.0

    def _key(self, system: str, user: str) -> str:
        c = self.cfg
        req = {"model": c.model, "temperature": c.temperature, "max_tokens": c.max_tokens,
               "system": system, "user": user}
        return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()

    def _cost(self, usage: dict) -> float:
        if usage.get("cost") is not None:
            return float(usage["cost"])
        return (usage.get("prompt_tokens", 0) * self.cfg.in_price_per_m
                + usage.get("completion_tokens", 0) * self.cfg.out_price_per_m) / 1e6

    def _post(self, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        attempt = 0
        while True:
            try:
                return self.transport(headers, body)
            except TransientHTTPError:
                if attempt >= self.cfg.max_retries:
                    raise
                self.sleep(min(60, 2 ** attempt))
                attempt += 1

    def complete(self, system: str, user: str) -> str:
        c = self.cfg
        path = self.cache_dir / f"{self._key(system, user)}.json"
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())["content"]
        if self.spent_usd >= c.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f} of the ${c.budget_usd:.2f} budget")
        body = {
            "model": c.model,
            "messages": [
                {"role": "system",
                 "content": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": user},
            ],
            "temperature": c.temperature,
            "max_tokens": c.max_tokens,
            "usage": {"include": True},
        }
        resp = self._post(body)
        usage = resp.get("usage") or {}
        cost = self._cost(usage)
        self.calls += 1
        self.spent_usd += cost
        content = resp["choices"][0]["message"].get("content") or ""
        record = {"model": c.model, "temperature": c.temperature, "max_tokens": c.max_tokens,
                  "system_sha256": hashlib.sha256(system.encode()).hexdigest(), "user": user,
                  "content": content, "usage": usage, "cost_usd": cost}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, indent=1))
        os.replace(tmp, path)  # atomic: an interrupted write never leaves a broken cache entry
        return content


def load_api_key(env_file: str | Path = ".env", var: str = "OPEN_ROUTER_KEY") -> str:
    """`var` from the environment, else its line in `env_file` (the last, as a shell would); no other variable is
    parsed or returned."""
    if os.environ.get(var):
        return os.environ[var]
    path = Path(env_file)
    found = None
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if not line.startswith(var):
                continue
            rest = line[len(var):].lstrip()
            if not rest.startswith("="):
                continue
            value = rest[1:].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            found = value or found
    if not found:
        raise KeyError(f"{var} is not set in the environment or in {path}")
    return found


def parse_json_object(text: str) -> dict:
    """The first JSON object in `text` (code fences and surrounding prose are skipped); ValueError if none."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            return obj
        i = text.find("{", i + 1)
    raise ValueError("no JSON object in the text")

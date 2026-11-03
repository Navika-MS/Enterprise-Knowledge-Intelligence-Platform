"""Local LLM through Ollama (default qwen2.5:3b).

keep_alive keeps the model in RAM between questions so there is no reload delay. The small LLM
protocol below means another backend could be added later without touching the pipeline.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Iterator, Protocol

import httpx

from config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str
    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]: ...
    def complete(self, messages: list[dict], json_mode: bool = False, max_tokens: int | None = None) -> str: ...
    def health(self) -> dict: ...


class OllamaLLM:
    def __init__(self, s: Settings):
        self.s = s
        self.name = f"ollama/{s.ollama_model}"
        self.last_stats: dict = {}   # token counts and speeds of the last streamed answer (for profiling)
        self.client = httpx.Client(base_url=s.ollama_url, timeout=httpx.Timeout(s.llm_timeout_s, connect=5))

    def _options(self) -> dict:
        # Every request (and the warm-up) must use the same num_ctx/num_thread: if they change,
        # Ollama reloads the model, which costs 10+ seconds on the next question.
        o = {"temperature": self.s.llm_temperature, "num_ctx": self.s.ollama_num_ctx}
        threads = self.s.ollama_num_thread or max(1, (os.cpu_count() or 2) // 2)
        o["num_thread"] = threads
        return o

    def _payload(self, messages, stream, json_mode=False, max_tokens=None):
        p = {"model": self.s.ollama_model, "messages": messages, "stream": stream,
             "keep_alive": self.s.ollama_keep_alive,
             "options": {**self._options(), "num_predict": max_tokens or self.s.llm_max_tokens}}
        if json_mode:
            p["format"] = "json"
        return p

    def stream(self, messages, max_tokens=None):
        try:
            with self.client.stream("POST", "/api/chat", json=self._payload(messages, True, max_tokens=max_tokens)) as r:
                if r.status_code != 200:
                    raise LLMError(f"Ollama returned {r.status_code}: {r.read().decode()[:200]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMError(data["error"])
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        self.last_stats = _ollama_stats(data)
                        break
        except httpx.HTTPError as e:
            raise LLMError(f"Cannot reach Ollama at {self.s.ollama_url}: {e}") from e

    def complete(self, messages, json_mode=False, max_tokens=None):
        try:
            r = self.client.post("/api/chat", json=self._payload(messages, False, json_mode, max_tokens))
            r.raise_for_status()
            return r.json()["message"]["content"]
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e}") from e

    def warmup(self) -> None:
        """Load the model into memory at startup so the first question is not slow."""
        try:
            # A real 1-token chat with the system prompt: loads the model with the same options as
            # the questions will use, and puts the system prompt in Ollama's cache.
            from services.prompts import SYSTEM_PROMPT
            self.client.post("/api/chat", json={
                "model": self.s.ollama_model, "stream": False, "keep_alive": self.s.ollama_keep_alive,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Hi"}],
                "options": {**self._options(), "num_predict": 1}}, timeout=300)
            log.info("LLM %s loaded and warm", self.s.ollama_model)
        except Exception as e:
            log.warning("Ollama warm-up failed: %s", e)

    def health(self):
        try:
            tags = self.client.get("/api/tags", timeout=3).json()
            names = [m["name"] for m in tags.get("models", [])]
            ok = any(n == self.s.ollama_model or n.startswith(self.s.ollama_model + ":") for n in names)
            return {"ok": ok, "detail": "ready" if ok else f"model {self.s.ollama_model} not pulled yet",
                    "available_models": names}
        except Exception as e:
            return {"ok": False, "detail": f"Ollama not reachable: {e}"}


def _ollama_stats(d: dict) -> dict:
    """Ollama's own timings (nanoseconds) -> seconds and tokens per second."""
    ns = 1e9
    pe, pd = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0) / ns
    ec, ed = d.get("eval_count", 0), d.get("eval_duration", 0) / ns
    return {"model_load_s": round(d.get("load_duration", 0) / ns, 2),
            "prompt_tokens": pe, "prompt_s": round(pd, 2), "prompt_tok_per_s": round(pe / pd, 1) if pd else None,
            "answer_tokens": ec, "answer_s": round(ed, 2), "answer_tok_per_s": round(ec / ed, 1) if ed else None}


def build_llm(s: Settings) -> LLM:
    return OllamaLLM(s)


def parse_json(text: str) -> dict:
    """Small models sometimes wrap JSON in prose or code fences; take the outermost object."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise

"""Cached OpenAI-compatible Bailian / DashScope API client with JSON extraction and cost tracking."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class BailianLLMClient:
    """Thread-safe disk-cached LLM client for DashScope/Bailian models."""

    def __init__(
        self,
        model: str = "qwen3.7-plus",
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        cache_dir: Optional[str | Path] = None,
        enable_thinking: bool = False,
        temperature: float = 0.4,
        max_tokens: int = 2400,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("API key must be set via argument, DASHSCOPE_API_KEY, or OPENAI_API_KEY.")
        self.base_url = base_url
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        # Auto-expand max_tokens for reasoning/thinking models so internal CoT never truncates JSON!
        m_low = model.lower()
        is_reasoning = any(
            tok in m_low for tok in ("deepseek", "kimi", "glm-5", "r1", "qwq", "gemini-3", "gemini-2.5", "o1", "o3", "o4")
        )
        self.max_tokens = max(max_tokens, 8192) if is_reasoning else max_tokens

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=150.0)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            "api_calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_latency_s": 0.0,
        }

    def _cache_path(self, key_payload: Dict[str, Any]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:24]
        return self.cache_dir / f"{self.model.replace('/', '_')}_{digest}.json"

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> str:
        temp = self.temperature if temperature is None else temperature
        mtok = self.max_tokens if max_tokens is None else max_tokens
        key_payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
            "enable_thinking": self.enable_thinking,
        }
        cpath = self._cache_path(key_payload) if use_cache else None
        if cpath and cpath.exists():
            with open(cpath, "r", encoding="utf-8") as f:
                cached = json.load(f)
            self.stats["cache_hits"] += 1
            return cached["content"]

        last_err: Optional[Exception] = None
        for attempt in range(1, 5):
            t0 = time.time()
            try:
                extra_body: Dict[str, Any] = {}
                if "qwen3" in self.model.lower() and "dashscope" in self.base_url.lower():
                    extra_body["enable_thinking"] = self.enable_thinking
                req_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": mtok,
                }
                if extra_body:
                    req_kwargs["extra_body"] = extra_body
                if "dashscope" in self.base_url.lower():
                    req_kwargs["extra_headers"] = {
                        "X-DashScope-DataInspection": '{"input": "disable", "output": "disable"}'
                    }
                resp = self.client.chat.completions.create(**req_kwargs)
                content = resp.choices[0].message.content or ""
                latency = time.time() - t0
                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                self.stats["api_calls"] += 1
                self.stats["prompt_tokens"] += pt
                self.stats["completion_tokens"] += ct
                self.stats["total_latency_s"] = round(self.stats["total_latency_s"] + latency, 3)

                if cpath:
                    with open(cpath, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "model": self.model,
                                "content": content,
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "latency_s": round(latency, 3),
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                return content
            except Exception as exc:
                last_err = exc
                time.sleep(min(2.0 * attempt, 8.0))
        raise RuntimeError(f"Bailian API call failed after 4 attempts: {last_err!r}")

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> Any:
        text = self.chat(messages, temperature=temperature, max_tokens=max_tokens, use_cache=use_cache)
        return extract_json(text)


def extract_json(text: str) -> Any:
    """Robustly extract a JSON object or array from an LLM response (stripping <think> CoT blocks)."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    # Strip markdown fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    # Fallback: locate outermost {...} or [...]
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        s = cleaned.find(start_ch)
        e = cleaned.rfind(end_ch)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(cleaned[s : e + 1])
            except Exception:
                pass
    raise ValueError(f"Could not parse JSON from LLM output: {text[:400]}")

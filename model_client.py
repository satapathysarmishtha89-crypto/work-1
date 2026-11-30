"""Model client implementations (simulated local demo + real HTTP LLM APIs)."""

from __future__ import annotations

import json
import os
from typing import Protocol
import urllib.error
import urllib.request


class ModelClient(Protocol):
    """Minimal interface any text-generation backend must satisfy."""

    def generate(self, prompt: str) -> str:
        """Return raw text from the model for a given prompt."""
        ...


class SimulatedModelClient:
    """Deterministic mock model that simulates realistic LLM formatting/schema mistakes.

    Scenarios:
      - 'retry_recovery': Attempt 1 returns invalid JSON prose; Attempt 2 returns invalid
        field types/values; Attempt 3 returns valid JSON matching the schema.
      - 'markdown_fence': Returns valid JSON wrapped in markdown code fences and prose.
      - 'always_bad': Always returns invalid output to exercise max-retry/fallback paths.
      - 'always_valid': Immediately returns valid JSON on the first attempt.
    """

    def __init__(self, scenario: str = "retry_recovery") -> None:
        self.scenario = scenario
        self.calls: int = 0
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)

        if self.scenario == "always_valid":
            return json.dumps(
                {
                    "title": "Checkout fails with 500 error on Visa cards",
                    "category": "bug",
                    "priority": "high",
                    "confidence": 0.92,
                    "action_items": [
                        "Inspect payment gateway logs for 500 errors",
                        "Reproduce checkout flow with Visa test card",
                    ],
                    "needs_human_review": False,
                }
            )

        if self.scenario == "markdown_fence":
            return (
                "Sure! Here is the structured JSON you asked for:\n"
                "```json\n"
                "{\n"
                '  "title": "Export CSV button unresponsive in Safari",\n'
                '  "category": "bug",\n'
                '  "priority": "medium",\n'
                '  "confidence": 0.86,\n'
                '  "action_items": ["Test CSV download handler in Safari 18"],\n'
                '  "needs_human_review": false\n'
                "}\n"
                "```\n"
                "Let me know if you need anything else."
            )

        if self.scenario == "always_bad":
            return '{"title": "Bad", "category": "unknown_type"}'

        # Default: "retry_recovery"
        if self.calls == 1:
            # Failure 1: Not valid JSON at all (conversational text + truncated JSON)
            return 'Here is the analysis: {"title": "Payment issue", "category": "bug"'

        if self.calls == 2:
            # Failure 2: Valid JSON syntax, but fails schema validation (bad enum, string confidence, missing field)
            return json.dumps(
                {
                    "title": "Double charge after checkout timeout",
                    "category": "payments",  # invalid enum
                    "priority": "urgent",  # invalid enum
                    "confidence": "0.88",  # wrong type
                    "action_items": [],  # too few items
                }
            )

        # Attempt 3+: Corrected after receiving validation feedback
        return json.dumps(
            {
                "title": "Double charge after checkout timeout",
                "category": "billing",
                "priority": "critical",
                "confidence": 0.91,
                "action_items": [
                    "Check duplicate payment idempotency keys in billing logs",
                    "Issue refund for duplicate charge if confirmed",
                    "Escalate checkout timeout trace to payments team",
                ],
                "needs_human_review": True,
            }
        )


class OpenAICompatibleClient:
    """Zero-dependency HTTP client for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleClient.")
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the requested schema.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible API error ({exc.code}): {detail}") from exc

        return body["choices"][0]["message"]["content"]


class GeminiClient:
    """Zero-dependency HTTP client for the Gemini Developer API (generateContent)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiClient.")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API error ({exc.code}): {detail}") from exc

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini API returned no candidates: {body}")
        return candidates[0]["content"]["parts"][0]["text"]


"""Core retry, repair, and validation pipeline for reliable structured JSON output."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from model_client import ModelClient
from schema import (
    TICKET_ANALYSIS_JSON_SCHEMA,
    SchemaValidationError,
    TicketAnalysis,
    parse_json_object,
    validate_ticket_analysis,
)

FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class StructuredOutputError(RuntimeError):
    """Raised when valid typed output cannot be obtained within the retry budget."""

    def __init__(self, attempts: int, last_error: SchemaValidationError) -> None:
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(
            f"Failed to obtain valid TicketAnalysis after {attempts} attempt(s): {last_error}"
        )


@dataclass(frozen=True)
class GenerationResult:
    """Validated result together with execution metadata for observability."""

    data: TicketAnalysis
    attempts: int
    used_local_repair: bool
    used_fallback: bool
    history: list[str]


def build_initial_prompt(input_text: str) -> str:
    """Build the initial prompt instructing the model to match the JSON schema."""
    schema_str = json.dumps(TICKET_ANALYSIS_JSON_SCHEMA, indent=2)
    return (
        "Analyze the user message below and return ONLY a single JSON object matching "
        "this JSON Schema exactly. Do not include markdown fences or extra commentary.\n\n"
        f"JSON Schema:\n{schema_str}\n\n"
        f"User message:\n{input_text}"
    )


def build_repair_prompt(
    input_text: str,
    previous_output: str,
    errors: list[str],
) -> str:
    """Build a follow-up prompt showing the model its invalid output and exact errors."""
    schema_str = json.dumps(TICKET_ANALYSIS_JSON_SCHEMA, indent=2)
    error_lines = "\n".join(f"- {err}" for err in errors)
    return (
        "Your previous response did not match the required JSON Schema.\n"
        "Fix every error listed below and return ONLY a valid JSON object.\n\n"
        f"Validation errors:\n{error_lines}\n\n"
        f"Previous invalid output:\n{previous_output}\n\n"
        f"Required JSON Schema:\n{schema_str}\n\n"
        f"Original user message:\n{input_text}"
    )


def try_extract_json_locally(raw_text: str) -> str | None:
    """Attempt deterministic cleanup when a model wraps JSON in markdown fences or prose."""
    stripped = raw_text.strip()
    fence_match = FENCED_JSON_RE.search(stripped)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace : last_brace + 1]
        if candidate != stripped:
            return candidate
    return None


def parse_and_validate(raw_text: str) -> tuple[TicketAnalysis, bool]:
    """Validate raw text strictly; if parsing fails, try deterministic JSON extraction once."""
    try:
        parsed = parse_json_object(raw_text)
        return validate_ticket_analysis(parsed, raw_output=raw_text), False
    except SchemaValidationError as initial_err:
        repaired_text = try_extract_json_locally(raw_text)
        if repaired_text is None:
            raise initial_err
        parsed = parse_json_object(repaired_text)
        return validate_ticket_analysis(parsed, raw_output=raw_text), True


def safe_fallback_analysis(input_text: str) -> TicketAnalysis:
    """Return a guaranteed valid, conservative TicketAnalysis for human triage."""
    snippet = " ".join(input_text.strip().split())
    title = snippet[:97] + "..." if len(snippet) > 100 else snippet
    if len(title) < 3:
        title = "Unparsed support ticket"
    return TicketAnalysis(
        title=title,
        category="question",
        priority="medium",
        confidence=0.0,
        action_items=["Manually review ticket because model output failed validation"],
        needs_human_review=True,
    )


def get_validated_ticket_analysis(
    client: ModelClient,
    input_text: str,
    max_retries: int = 3,
    fallback_on_failure: bool = True,
) -> GenerationResult:
    """Call the model, validate against schema, and repair/retry until valid typed data is returned."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")

    prompt = build_initial_prompt(input_text)
    history: list[str] = []
    last_error: SchemaValidationError | None = None

    for attempt in range(1, max_retries + 1):
        raw_output = client.generate(prompt)
        try:
            validated, used_local_repair = parse_and_validate(raw_output)
            note = "valid (repaired formatting locally)" if used_local_repair else "valid"
            history.append(f"Attempt {attempt}: {note}")
            return GenerationResult(
                data=validated,
                attempts=attempt,
                used_local_repair=used_local_repair,
                used_fallback=False,
                history=history,
            )
        except SchemaValidationError as exc:
            last_error = exc
            history.append(f"Attempt {attempt}: rejected -> {'; '.join(exc.errors)}")
            prompt = build_repair_prompt(input_text, raw_output, exc.errors)

    assert last_error is not None
    if fallback_on_failure:
        history.append(
            f"Fallback triggered after {max_retries} failed attempt(s); returning safe typed default."
        )
        return GenerationResult(
            data=safe_fallback_analysis(input_text),
            attempts=max_retries,
            used_local_repair=False,
            used_fallback=True,
            history=history,
        )

    raise StructuredOutputError(attempts=max_retries, last_error=last_error)


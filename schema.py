"""Typed output schema and strict validation for structured model responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Literal, get_args

Category = Literal["bug", "feature", "question", "billing"]
Priority = Literal["low", "medium", "high", "critical"]

VALID_CATEGORIES: tuple[str, ...] = get_args(Category)
VALID_PRIORITIES: tuple[str, ...] = get_args(Priority)

# JSON Schema shared with model prompts and API structured-output configs.
TICKET_ANALYSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title",
        "category",
        "priority",
        "confidence",
        "action_items",
        "needs_human_review",
    ],
    "properties": {
        "title": {
            "type": "string",
            "minLength": 3,
            "maxLength": 100,
            "description": "Short summary of the request.",
        },
        "category": {
            "type": "string",
            "enum": list(VALID_CATEGORIES),
        },
        "priority": {
            "type": "string",
            "enum": list(VALID_PRIORITIES),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "action_items": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": {"type": "string", "minLength": 1},
        },
        "needs_human_review": {
            "type": "boolean",
        },
    },
}


class SchemaValidationError(ValueError):
    """Raised when model output cannot be parsed or fails schema validation."""

    def __init__(self, errors: list[str], raw_output: str = "") -> None:
        self.errors = errors
        self.raw_output = raw_output
        summary = "; ".join(errors)
        super().__init__(f"Output failed validation: {summary}")


@dataclass(frozen=True)
class TicketAnalysis:
    """Validated, strongly typed representation of a support ticket analysis."""

    title: str
    category: Category
    priority: Priority
    confidence: float
    action_items: list[str]
    needs_human_review: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse raw text strictly as a JSON object (dict)."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(
            [f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"],
            raw_output=raw_text,
        ) from exc

    if not isinstance(parsed, dict):
        raise SchemaValidationError(
            [f"Expected top-level JSON object, got {type(parsed).__name__}"],
            raw_output=raw_text,
        )
    return parsed


def validate_ticket_analysis(data: dict[str, Any], raw_output: str = "") -> TicketAnalysis:
    """Validate a parsed dict against TicketAnalysis rules and return a typed instance."""
    errors: list[str] = []
    required_keys = set(TICKET_ANALYSIS_JSON_SCHEMA["required"])
    actual_keys = set(data.keys())

    missing = sorted(required_keys - actual_keys)
    if missing:
        errors.append(f"Missing required field(s): {', '.join(missing)}")

    extra = sorted(actual_keys - required_keys)
    if extra:
        errors.append(f"Unexpected extra field(s): {', '.join(extra)}")

    title = data.get("title")
    if "title" in data:
        if not isinstance(title, str) or not title.strip():
            errors.append("'title' must be a non-empty string")
        elif not (3 <= len(title.strip()) <= 100):
            errors.append("'title' length must be between 3 and 100 characters")

    category = data.get("category")
    if "category" in data and category not in VALID_CATEGORIES:
        errors.append(
            f"'category' must be one of {list(VALID_CATEGORIES)}, got {category!r}"
        )

    priority = data.get("priority")
    if "priority" in data and priority not in VALID_PRIORITIES:
        errors.append(
            f"'priority' must be one of {list(VALID_PRIORITIES)}, got {priority!r}"
        )

    confidence = data.get("confidence")
    if "confidence" in data:
        # Guard against bool because isinstance(True, int) is True in Python.
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            errors.append("'confidence' must be a number between 0.0 and 1.0")
        elif not (0.0 <= float(confidence) <= 1.0):
            errors.append(
                f"'confidence' must be between 0.0 and 1.0, got {confidence!r}"
            )

    action_items = data.get("action_items")
    cleaned_items: list[str] = []
    if "action_items" in data:
        if not isinstance(action_items, list):
            errors.append("'action_items' must be a list of non-empty strings")
        elif not (1 <= len(action_items) <= 5):
            errors.append("'action_items' must contain between 1 and 5 items")
        else:
            for idx, item in enumerate(action_items):
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"'action_items[{idx}]' must be a non-empty string")
                else:
                    cleaned_items.append(item.strip())

    needs_human_review = data.get("needs_human_review")
    if "needs_human_review" in data and not isinstance(needs_human_review, bool):
        errors.append("'needs_human_review' must be a boolean")

    if errors:
        raise SchemaValidationError(errors, raw_output=raw_output)

    return TicketAnalysis(
        title=title.strip(),
        category=category,  # type: ignore[arg-type]
        priority=priority,  # type: ignore[arg-type]
        confidence=round(float(confidence), 4),
        action_items=cleaned_items,
        needs_human_review=needs_human_review,
    )


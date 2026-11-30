"""Unit tests for schema validation, local JSON repair, and retry-with-feedback."""

from __future__ import annotations

import unittest

from model_client import SimulatedModelClient
from reliable_json import (
    StructuredOutputError,
    get_validated_ticket_analysis,
    parse_and_validate,
)
from schema import (
    SchemaValidationError,
    TicketAnalysis,
    parse_json_object,
    validate_ticket_analysis,
)


class SchemaValidationTests(unittest.TestCase):
    def test_valid_payload_returns_typed_dataclass(self) -> None:
        payload = {
            "title": "Login fails on Safari",
            "category": "bug",
            "priority": "high",
            "confidence": 0.9,
            "action_items": ["Check Safari cookies", "Inspect auth logs"],
            "needs_human_review": False,
        }
        result = validate_ticket_analysis(payload)
        self.assertIsInstance(result, TicketAnalysis)
        self.assertEqual(result.category, "bug")
        self.assertEqual(result.confidence, 0.9)
        self.assertFalse(result.needs_human_review)

    def test_rejects_malformed_json_and_non_object_json(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_json_object("{bad json")

        with self.assertRaises(SchemaValidationError):
            parse_json_object('["not", "an", "object"]')

    def test_rejects_missing_and_extra_fields(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_ticket_analysis({"title": "Only a title"})
        self.assertIn("Missing required field(s)", str(ctx.exception))

        payload = {
            "title": "Valid title",
            "category": "question",
            "priority": "low",
            "confidence": 0.5,
            "action_items": ["Reply to user"],
            "needs_human_review": False,
            "unexpected": 123,
        }
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_ticket_analysis(payload)
        self.assertIn("Unexpected extra field(s)", str(ctx.exception))

    def test_rejects_invalid_types_enums_and_ranges(self) -> None:
        bad_payload = {
            "title": "  ",
            "category": "sales",
            "priority": "urgent",
            "confidence": True,  # bool must not pass as numeric confidence
            "action_items": [],
            "needs_human_review": "no",
        }
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_ticket_analysis(bad_payload)
        message = str(ctx.exception)
        self.assertIn("'title'", message)
        self.assertIn("'category'", message)
        self.assertIn("'priority'", message)
        self.assertIn("'confidence'", message)
        self.assertIn("'action_items'", message)
        self.assertIn("'needs_human_review'", message)

        out_of_range = {
            "title": "Valid title",
            "category": "bug",
            "priority": "medium",
            "confidence": 1.5,
            "action_items": ["Check logs"],
            "needs_human_review": False,
        }
        with self.assertRaises(SchemaValidationError):
            validate_ticket_analysis(out_of_range)


class RepairAndRetryTests(unittest.TestCase):
    def test_local_repair_extracts_fenced_json_and_validates(self) -> None:
        client = SimulatedModelClient(scenario="markdown_fence")
        result = get_validated_ticket_analysis(client, "CSV download broken in Safari")
        self.assertEqual(result.attempts, 1)
        self.assertTrue(result.used_local_repair)
        self.assertFalse(result.used_fallback)
        self.assertIsInstance(result.data, TicketAnalysis)

    def test_local_repair_still_rejects_invalid_schema_inside_fences(self) -> None:
        bad_fenced = '```json\n{"title": "Hi", "category": "wrong"}\n```'
        with self.assertRaises(SchemaValidationError):
            parse_and_validate(bad_fenced)

    def test_retry_with_validation_feedback_recovers(self) -> None:
        client = SimulatedModelClient(scenario="retry_recovery")
        result = get_validated_ticket_analysis(
            client, "Customer charged twice after checkout timeout", max_retries=3
        )
        self.assertEqual(result.attempts, 3)
        self.assertFalse(result.used_fallback)
        self.assertEqual(result.data.category, "billing")
        self.assertEqual(result.data.priority, "critical")
        # Ensure error feedback was included in subsequent prompts
        self.assertIn("Validation errors:", client.prompts[1])
        self.assertIn("Validation errors:", client.prompts[2])

    def test_exhausted_retries_fallback_and_strict_error(self) -> None:
        client = SimulatedModelClient(scenario="always_bad")
        fallback_result = get_validated_ticket_analysis(
            client, "Urgent login issue", max_retries=2, fallback_on_failure=True
        )
        self.assertTrue(fallback_result.used_fallback)
        self.assertTrue(fallback_result.data.needs_human_review)
        self.assertEqual(fallback_result.data.confidence, 0.0)
        self.assertIsInstance(fallback_result.data, TicketAnalysis)

        strict_client = SimulatedModelClient(scenario="always_bad")
        with self.assertRaises(StructuredOutputError) as ctx:
            get_validated_ticket_analysis(
                strict_client,
                "Urgent login issue",
                max_retries=2,
                fallback_on_failure=False,
            )
        self.assertEqual(ctx.exception.attempts, 2)


if __name__ == "__main__":
    unittest.main()

"""CLI entry point demonstrating reliable schema-validated JSON output from a model."""

from __future__ import annotations

import argparse
import json
import sys

from model_client import (
    GeminiClient,
    ModelClient,
    OpenAICompatibleClient,
    SimulatedModelClient,
)
from reliable_json import get_validated_ticket_analysis

DEFAULT_SAMPLE_TICKET = (
    "Customer reports they were charged twice after the checkout page timed out "
    "with a 504 error on their Visa card."
)


def build_client(provider: str, scenario: str, model: str | None) -> ModelClient:
    """Create the requested model backend."""
    if provider == "mock":
        return SimulatedModelClient(scenario=scenario)
    if provider == "gemini":
        return GeminiClient(model=model or "gemini-2.5-flash")
    if provider == "openai":
        return OpenAICompatibleClient(model=model or "gpt-4o-mini")
    raise ValueError(f"Unsupported provider: {provider}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Make a model return validated, strongly typed JSON."
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "openai"],
        default="mock",
        help="Model backend to use (default: mock, runs offline without API keys).",
    )
    parser.add_argument(
        "--scenario",
        choices=["retry_recovery", "markdown_fence", "always_bad", "always_valid"],
        default="retry_recovery",
        help="Simulated failure scenario when --provider=mock (default: retry_recovery).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name for gemini or openai providers.",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_SAMPLE_TICKET,
        help="Ticket or user message to analyze.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum model attempts before fallback/error (default: 3).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Raise and exit non-zero instead of returning a safe typed fallback on exhaustion.",
    )
    args = parser.parse_args(argv)

    client = build_client(args.provider, args.scenario, args.model)
    result = get_validated_ticket_analysis(
        client=client,
        input_text=args.text,
        max_retries=args.max_retries,
        fallback_on_failure=not args.strict,
    )

    print("Execution trace:")
    for entry in result.history:
        print(f"  - {entry}")

    print("\nTyped output (TicketAnalysis):")
    print(f"  Python type: {type(result.data).__name__}")
    print(f"  Attempts:    {result.attempts}")
    print(f"  Fallback:    {result.used_fallback}")
    print(json.dumps(result.data.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())


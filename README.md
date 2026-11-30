# Reliable Typed JSON from a Model (Level 2 Drill)

A small, zero-dependency Python script that forces LLM output into a strict schema, rejects invalid responses, and runs a repair + retry loop so calling code always receives valid, strongly typed data (`TicketAnalysis`).

## What This Includes

1. **A strict schema (`schema.py`)**
   - `TICKET_ANALYSIS_JSON_SCHEMA` defines exact required keys, disallowed extra fields (`additionalProperties: false`), allowed enum values (`category`, `priority`), numeric bounds (`confidence` in `[0.0, 1.0]`), array length limits (`action_items` 1–5), and boolean flags (`needs_human_review`).
   - `TicketAnalysis` (`@dataclass(frozen=True)`) provides a strongly typed Python object returned to callers.

2. **Validation that rejects bad output (`schema.py`)**
   - `parse_json_object` rejects malformed JSON or non-object JSON (e.g. arrays/strings).
   - `validate_ticket_analysis` collects every schema violation (missing keys, extra keys, wrong types including rejecting `bool` for numeric `confidence`, invalid enums, out-of-range numbers, empty strings) and raises `SchemaValidationError`.

3. **Retry and repair path (`reliable_json.py`)**
   - **Local deterministic repair**: If the model wraps valid JSON in markdown code fences (` ```json ... ``` `) or conversational text, `try_extract_json_locally` extracts the JSON object and re-runs full schema validation.
   - **Retry with error feedback**: When parsing or schema validation fails, `build_repair_prompt` sends the model's invalid output and the exact list of validation errors back to the model (up to `--max-retries`, default `3`).
   - **Safe typed fallback (configurable)**: If all retries are exhausted, `get_validated_ticket_analysis` returns a conservative `TicketAnalysis` with `needs_human_review=True` and `confidence=0.0` (or raises `StructuredOutputError` when `--strict` is passed).

## Project Structure

- `schema.py` — `TicketAnalysis` dataclass, `TICKET_ANALYSIS_JSON_SCHEMA`, and strict validators.
- `model_client.py` — `ModelClient` protocol plus `SimulatedModelClient` (offline demo), `GeminiClient`, and `OpenAICompatibleClient`.
- `reliable_json.py` — Local repair, error-feedback retry loop, and safe fallback orchestration.
- `main.py` — CLI entry point.
- `test_reliable_json.py` — Unit tests covering validation, local repair, retry recovery, and fallback/strict error behavior.

## How to Run

Requires Python 3.10+ (uses only the Python standard library — no `pip install` needed).

### 1. Run the offline demo (default)

Simulates a model failing twice (truncated JSON on attempt 1, wrong enum/type/missing field on attempt 2) and recovering on attempt 3 after receiving validation feedback:

```bash
python main.py
```

Try other simulated scenarios:

```bash
python main.py --scenario markdown_fence
python main.py --scenario always_bad
python main.py --scenario always_bad --strict
```

### 2. Run against a real model API

**Gemini:**

```bash
export GEMINI_API_KEY="your-key"   # PowerShell: $env:GEMINI_API_KEY="your-key"
python main.py --provider gemini --text "App crashes whenever I upload a 10MB PDF."
```

**OpenAI-compatible:**

```bash
export OPENAI_API_KEY="your-key"   # PowerShell: $env:OPENAI_API_KEY="your-key"
python main.py --provider openai --text "Can we get SSO support for our team?"
```

### 3. Run the unit tests

```bash
python -m unittest -v
```

## Decisions & Trade-offs

- **Zero external dependencies**: Implemented schema validation and HTTP clients using the Python standard library (`dataclasses`, `json`, `urllib.request`) instead of requiring `pydantic` or vendor SDKs so anyone can clone and run the script immediately.
- **Explicit schema + type guards in Python**: Because `isinstance(True, int)` evaluates to `True` in Python, `validate_ticket_analysis` explicitly rejects booleans for `confidence`.
- **Two-tier repair (cheap local cleanup first, model retry second)**: Stripping markdown fences locally saves an extra API call when the JSON payload itself is already valid, while semantic/type errors still go back to the model with exact error messages.
- **Fallback vs. raising on retry exhaustion**: Defaulting to a conservative `needs_human_review=True` `TicketAnalysis` guarantees callers always receive valid, typed data, while `--strict` (`fallback_on_failure=False`) supports callers that prefer failing fast with `StructuredOutputError`.


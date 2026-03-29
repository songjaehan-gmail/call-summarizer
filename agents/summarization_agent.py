"""Summarization Agent — generates structured summaries using Claude."""

import json
import os

from models.schemas import SummaryOutput

_SYSTEM_PROMPT = """You are an expert call center analyst. Your job is to analyze customer service call transcripts and produce structured summaries.

FACTUAL: Only include information explicitly stated in the transcript. Do not infer, assume, or add context not present in the conversation.

BALANCED: Do not assign blame to the agent or customer. Use neutral, objective language. Describe what happened — not who was at fault. Avoid emotionally charged words.

PRIVATE: Do not repeat, highlight, or emphasize personal details (names, account numbers, phone numbers, addresses). Refer to parties as "the agent" and "the customer" only.

Always respond with valid JSON matching the exact schema provided."""

_USER_PROMPT_TEMPLATE = """Analyze this call center transcript and return a JSON summary.

TRANSCRIPT:
{transcript}

REQUIREMENTS:
- FACTUAL: Every point must be directly supported by something said in the transcript. Do not add assumptions.
- BALANCED: Use neutral language. Do not favor agent or customer. Do not assign blame.
- PRIVATE: Use "the agent" and "the customer" — never repeat names, account numbers, or personal details.

Return JSON with exactly these fields:
{{
  "summary": "<2-4 sentence neutral overview of the call>",
  "key_points": ["<point 1>", "<point 2>", ...],
  "action_items": ["<action 1>", ...],
  "topics": ["<topic 1>", ...],
  "sentiment": "<positive|neutral|negative>",
  "resolution_status": "<resolved|unresolved|escalated|follow_up_needed>"
}}

Rules:
- key_points: 3-5 items
- action_items: list what needs follow-up (empty list if none)
- topics: 2-5 main subjects discussed
- sentiment: overall customer sentiment
- resolution_status: was the customer's issue resolved?"""


def run(state: dict) -> dict:
    """
    Summarize the transcript using Claude.

    Reads: state["transcript"]
    Writes: state["summary"]
    """
    errors: list[str] = state.get("errors", [])
    if errors:
        return state

    transcript: str = state.get("transcript", "").strip()
    if not transcript:
        return {**state, "errors": errors + ["Summarization: transcript is empty"]}

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        model = os.getenv("CLAUDE_SUMMARIZATION_MODEL", "claude-sonnet-4-6")

        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": _USER_PROMPT_TEMPLATE.format(transcript=transcript[:8000]),
                }
            ],
        )

        raw_json = response.content[0].text.strip()
        # Strip markdown code fences if present
        if raw_json.startswith("```"):
            raw_json = raw_json.split("```")[1]
            if raw_json.startswith("json"):
                raw_json = raw_json[4:]
            raw_json = raw_json.strip()

        data = json.loads(raw_json)
        summary = SummaryOutput(**data)

        # Grounding check — verify key points are supported by the transcript
        grounding_warnings = _check_grounding(summary, transcript, client)

        trace_msg = f"✓ Summarization: {len(summary.key_points)} key points, sentiment={summary.sentiment}, status={summary.resolution_status}"
        new_state = {**state, "summary": summary, "trace": state.get("trace", []) + [trace_msg]}
        if grounding_warnings:
            existing = new_state.get("warnings", [])
            new_state["warnings"] = existing + grounding_warnings
            new_state["trace"] = new_state["trace"] + [f"⚠ Grounding: {len(grounding_warnings)} unverified key point(s)"]
        return new_state

    except KeyError:
        return {**state, "errors": errors + ["Summarization: ANTHROPIC_API_KEY not set"]}
    except json.JSONDecodeError as e:
        return {**state, "errors": errors + [f"Summarization: invalid JSON from model — {e}"]}
    except Exception as e:
        return {**state, "errors": errors + [f"Summarization error: {e}"]}


_GROUNDING_PROMPT = """You are a fact-checker for call center summaries.

Given a transcript and a summary, check whether each key point in the summary is directly supported by the transcript.

Return JSON:
{{
  "ungrounded": ["<key point that has no evidence in transcript>", ...]
}}

Return an empty list if all key points are grounded. Be strict — if a point cannot be traced to specific words in the transcript, flag it.

TRANSCRIPT:
{transcript}

KEY POINTS TO VERIFY:
{key_points}"""


def _check_grounding(summary: "SummaryOutput", transcript: str, client: "anthropic.Anthropic") -> list[str]:
    """
    Ask Claude Haiku to verify each key point is grounded in the transcript.
    Returns a list of warning strings for any ungrounded points.
    """
    try:
        key_points_text = "\n".join(f"- {p}" for p in summary.key_points)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": _GROUNDING_PROMPT.format(
                    transcript=transcript[:6000],
                    key_points=key_points_text,
                ),
            }],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        result = json.loads(raw)
        ungrounded = result.get("ungrounded", [])
        return [f"Grounding warning: key point not supported by transcript — '{p}'" for p in ungrounded]
    except Exception:
        # Grounding check is non-blocking — never fail the pipeline
        return []

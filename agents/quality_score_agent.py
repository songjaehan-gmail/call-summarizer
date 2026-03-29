"""Quality Scoring Agent — evaluates tone, professionalism, and resolution."""

import json
import os

from models.schemas import QAScore

_SYSTEM_PROMPT = """You are a call center QA specialist. You evaluate agent performance using a structured rubric.

Scoring scale: 0 = very poor, 5 = acceptable, 10 = excellent.
Always respond with valid JSON matching the schema exactly."""

_USER_PROMPT_TEMPLATE = """Evaluate this call center transcript using the QA rubric below.

TRANSCRIPT:
{transcript}

RUBRIC CRITERIA:
1. empathy_score (0-10): Did the agent acknowledge customer feelings and show understanding?
2. professionalism_score (0-10): Was language appropriate, courteous, and on-brand?
3. resolution_score (0-10): How effectively was the customer's issue resolved?
4. communication_score (0-10): Was the agent clear, concise, and easy to follow?
5. overall_score (0-10): Weighted average (resolution 35%, professionalism 25%, empathy 25%, communication 15%)

Return JSON with exactly these fields:
{{
  "empathy_score": <0-10>,
  "professionalism_score": <0-10>,
  "resolution_score": <0-10>,
  "communication_score": <0-10>,
  "overall_score": <0-10>,
  "strengths": ["<strength 1>", ...],
  "improvements": ["<area 1>", ...],
  "rubric_notes": "<2-3 sentences justifying the scores>"
}}

Rules:
- strengths: 1-3 notable positive behaviors
- improvements: 1-3 actionable improvement areas (empty list if excellent)
- Be specific and evidence-based — cite examples from the transcript"""


def run(state: dict) -> dict:
    """
    Score the call quality using Claude with a structured rubric.

    Reads: state["transcript"], state["summary"]
    Writes: state["qa_score"]
    """
    errors: list[str] = state.get("errors", [])
    if errors:
        return state

    transcript: str = state.get("transcript", "").strip()
    if not transcript:
        return {**state, "errors": errors + ["QA Scoring: transcript is empty"]}

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        model = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")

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
        if raw_json.startswith("```"):
            raw_json = raw_json.split("```")[1]
            if raw_json.startswith("json"):
                raw_json = raw_json[4:]
            raw_json = raw_json.strip()

        data = json.loads(raw_json)
        qa_score = QAScore(**data)
        trace_msg = f"✓ QA Scoring: overall={qa_score.overall_score:.1f}, empathy={qa_score.empathy_score:.1f}, resolution={qa_score.resolution_score:.1f}"
        return {**state, "qa_score": qa_score, "trace": state.get("trace", []) + [trace_msg]}

    except KeyError:
        return {**state, "errors": errors + ["QA Scoring: ANTHROPIC_API_KEY not set"]}
    except json.JSONDecodeError as e:
        return {**state, "errors": errors + [f"QA Scoring: invalid JSON from model — {e}"]}
    except Exception as e:
        return {**state, "errors": errors + [f"QA Scoring error: {e}"]}

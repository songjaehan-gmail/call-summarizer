"""Routing Agent — conditional flow control and fallback handling."""

from typing import Literal


def route_after_intake(state: dict) -> Literal["transcription", "error"]:
    """Route to transcription if intake succeeded, else to error handler."""
    if state.get("errors"):
        return "error"
    return "transcription"


def route_after_transcription(state: dict) -> Literal["summarization", "error"]:
    """Route to summarization if transcription succeeded."""
    if state.get("errors"):
        return "error"
    if not state.get("transcript"):
        return "error"
    return "summarization"


def route_after_summarization(state: dict) -> Literal["qa_scoring", "fallback_summary", "error"]:
    """
    Route to QA scoring if summarization succeeded.
    Fall back to a minimal summary if the LLM failed but transcript exists.
    """
    if state.get("errors"):
        # Check if it's a summarization error — try fallback
        if state.get("transcript") and any("Summarization" in e for e in state["errors"]):
            return "fallback_summary"
        return "error"
    if not state.get("summary"):
        return "fallback_summary"
    return "qa_scoring"


def run_fallback_summary(state: dict) -> dict:
    """
    Minimal fallback when the summarization LLM fails.
    Extracts first 500 chars of transcript as summary.
    """
    from models.schemas import SummaryOutput

    transcript: str = state.get("transcript", "")
    fallback = SummaryOutput(
        summary=f"[Fallback summary] {transcript[:500]}...",
        key_points=["Automatic summarization failed — review transcript manually"],
        action_items=["Manual review required"],
        topics=["Unknown"],
        sentiment="neutral",
        resolution_status="unresolved",
    )
    clean_errors = [e for e in state.get("errors", []) if "Summarization" not in e]
    trace = state.get("trace", []) + ["⚠ Routing: summarization failed → fallback summary applied"]
    return {**state, "summary": fallback, "errors": clean_errors, "trace": trace}


def route_after_qa(state: dict) -> Literal["end", "error"]:
    """Route to end if QA scoring succeeded."""
    if state.get("errors"):
        return "error"
    return "end"


def run_error_handler(state: dict) -> dict:
    """Log errors and mark state as failed — pipeline terminates here."""
    errors = state.get("errors", [])
    print(f"[Routing Agent] Pipeline failed with {len(errors)} error(s):")
    for err in errors:
        print(f"  - {err}")
    trace = state.get("trace", []) + [f"✗ Error handler: pipeline terminated ({len(errors)} error(s))"]
    return {**state, "failed": True, "trace": trace}

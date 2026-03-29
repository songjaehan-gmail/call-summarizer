"""LangGraph pipeline — orchestrates all agents into a state machine."""

import sys
import os

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, TypedDict, Optional

from langgraph.graph import END, START, StateGraph

from agents import (
    intake_agent,
    quality_score_agent,
    routing_agent,
    summarization_agent,
    transcription_agent,
)
from models.schemas import CallAnalysisResult, CallMetadata, QAScore, SummaryOutput


class CallState(TypedDict, total=False):
    # Input
    input_file: str
    call_id: Optional[str]

    # Populated by intake agent
    metadata: CallMetadata
    input_type: str
    raw_transcript_data: Optional[dict]

    # Populated by transcription agent
    transcript: str

    # Populated by summarization agent
    summary: SummaryOutput

    # Populated by QA scoring agent
    qa_score: QAScore

    # Error tracking
    errors: list[str]
    warnings: list[str]
    failed: bool
    # Execution trace
    trace: list[str]


def build_pipeline() -> StateGraph:
    graph = StateGraph(CallState)

    # Register nodes
    graph.add_node("intake", intake_agent.run)
    graph.add_node("transcription", transcription_agent.run)
    graph.add_node("summarization", summarization_agent.run)
    graph.add_node("fallback_summary", routing_agent.run_fallback_summary)
    graph.add_node("qa_scoring", quality_score_agent.run)
    graph.add_node("error_handler", routing_agent.run_error_handler)

    # Edges from START
    graph.add_edge(START, "intake")

    # Conditional edges
    graph.add_conditional_edges(
        "intake",
        routing_agent.route_after_intake,
        {"transcription": "transcription", "error": "error_handler"},
    )
    graph.add_conditional_edges(
        "transcription",
        routing_agent.route_after_transcription,
        {"summarization": "summarization", "error": "error_handler"},
    )
    graph.add_conditional_edges(
        "summarization",
        routing_agent.route_after_summarization,
        {
            "qa_scoring": "qa_scoring",
            "fallback_summary": "fallback_summary",
            "error": "error_handler",
        },
    )
    graph.add_edge("fallback_summary", "qa_scoring")
    graph.add_conditional_edges(
        "qa_scoring",
        routing_agent.route_after_qa,
        {"end": END, "error": "error_handler"},
    )
    graph.add_edge("error_handler", END)

    return graph.compile()


def run_pipeline(input_file: str, call_id: str | None = None) -> CallAnalysisResult | None:
    """
    Run the full call analysis pipeline on a file.

    Args:
        input_file: Path to audio or transcript JSON file
        call_id: Optional call ID (auto-generated if not provided)

    Returns:
        CallAnalysisResult on success, None on failure
    """
    pipeline = build_pipeline()
    initial_state: CallState = {
        "input_file": input_file,
        "call_id": call_id,
        "errors": [],
        "warnings": [],
        "trace": [],
    }

    final_state = pipeline.invoke(initial_state)

    if final_state.get("failed") or final_state.get("errors"):
        print(f"Pipeline completed with errors: {final_state.get('errors', [])}")
        # Return partial result if we have enough data
        if not final_state.get("metadata") or not final_state.get("transcript"):
            return None

    if not all(k in final_state for k in ("metadata", "transcript", "summary", "qa_score")):
        return None

    result = CallAnalysisResult(
        metadata=final_state["metadata"],
        transcript=final_state["transcript"],
        summary=final_state["summary"],
        qa_score=final_state["qa_score"],
        processing_errors=final_state.get("errors", []),
        processing_warnings=final_state.get("warnings", []),
        pipeline_trace=final_state.get("trace", []),
    )

    # Persist to Redis memory layer (best-effort — never block the pipeline)
    try:
        from memory.redis_store import is_available, save_result
        if is_available():
            save_result(result)
        else:
            print("[Memory] Redis not available — result not persisted")
    except Exception as e:
        print(f"[Memory] Failed to save result: {e}")

    return result

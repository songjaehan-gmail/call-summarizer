"""Call Intake Agent — validates inputs and extracts metadata."""

import os
import uuid
from datetime import datetime
from pathlib import Path

from models.schemas import CallMetadata, InputType
from utils.validation import (
    ValidationError,
    detect_input_type,
    validate_audio_file,
    validate_transcript_file,
)


def run(state: dict) -> dict:
    """
    Validate the incoming file and populate metadata.

    Reads: state["input_file"]
    Writes: state["metadata"], state["input_type"], state["raw_transcript_data"]
            state["errors"] (on failure)
    """
    file_path: str = state.get("input_file", "")

    if not file_path:
        return {**state, "errors": state.get("errors", []) + ["Intake: no input_file provided"], "trace": state.get("trace", []) + ["✗ Intake: no input_file provided"]}

    try:
        input_type_str = detect_input_type(file_path)
        path = Path(file_path)

        metadata = CallMetadata(
            call_id=state.get("call_id") or str(uuid.uuid4()),
            input_type=InputType(input_type_str),
            source_file=str(path.resolve()),
            timestamp=datetime.utcnow(),
        )

        if input_type_str == "audio":
            validate_audio_file(file_path)
            raw_transcript_data = None  # transcription agent handles this
        else:
            raw_transcript_data = validate_transcript_file(file_path)
            # Extract optional metadata from the transcript file itself
            file_meta = raw_transcript_data.get("metadata", {})
            if "duration" in file_meta:
                metadata.duration_seconds = float(file_meta["duration"])
            if "agent_id" in file_meta:
                metadata.agent_id = str(file_meta["agent_id"])
            if "customer_id" in file_meta:
                metadata.customer_id = str(file_meta["customer_id"])

        trace = state.get("trace", [])
        trace_msg = f"✓ Intake: {input_type_str} detected"
        if metadata.agent_id:
            trace_msg += f", agent {metadata.agent_id}"
        if metadata.duration_seconds:
            trace_msg += f", {int(metadata.duration_seconds)}s"
        return {
            **state,
            "metadata": metadata,
            "input_type": input_type_str,
            "raw_transcript_data": raw_transcript_data,
            "trace": trace + [trace_msg],
        }

    except ValidationError as e:
        return {**state, "errors": state.get("errors", []) + [f"Intake: {e}"], "trace": state.get("trace", []) + [f"✗ Intake validation failed: {e}"]}
    except Exception as e:
        return {**state, "errors": state.get("errors", []) + [f"Intake unexpected error: {e}"]}

"""Input validation utilities for the call summarizer pipeline."""

import json
import os
from pathlib import Path
from typing import Any

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".flac", ".webm"}
SUPPORTED_TRANSCRIPT_EXTENSIONS = {".json", ".txt"}
MAX_AUDIO_SIZE_MB = 25
MAX_TRANSCRIPT_SIZE_MB = 5


class ValidationError(Exception):
    pass


def validate_file_path(file_path: str) -> Path:
    path = Path(file_path)
    if not path.exists():
        raise ValidationError(f"File not found: {file_path}")
    if not path.is_file():
        raise ValidationError(f"Path is not a file: {file_path}")
    return path


def validate_audio_file(file_path: str) -> Path:
    path = validate_file_path(file_path)
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValidationError(
            f"Unsupported audio format '{path.suffix}'. "
            f"Supported: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}"
        )
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_AUDIO_SIZE_MB:
        raise ValidationError(
            f"Audio file too large: {size_mb:.1f}MB (max {MAX_AUDIO_SIZE_MB}MB)"
        )
    return path


def validate_transcript_file(file_path: str) -> dict[str, Any]:
    path = validate_file_path(file_path)
    if path.suffix.lower() not in SUPPORTED_TRANSCRIPT_EXTENSIONS:
        raise ValidationError(
            f"Unsupported transcript format '{path.suffix}'. "
            f"Supported: {', '.join(SUPPORTED_TRANSCRIPT_EXTENSIONS)}"
        )
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_TRANSCRIPT_SIZE_MB:
        raise ValidationError(
            f"Transcript too large: {size_mb:.1f}MB (max {MAX_TRANSCRIPT_SIZE_MB}MB)"
        )

    if path.suffix.lower() == ".json":
        with open(path) as f:
            data = json.load(f)
        return _validate_transcript_schema(data, str(path))
    else:
        # Plain text — wrap in expected schema
        with open(path) as f:
            text = f.read().strip()
        if not text:
            raise ValidationError(f"Transcript file is empty: {file_path}")
        return {"transcript": text, "metadata": {}}


def _validate_transcript_schema(data: dict[str, Any], source: str) -> dict[str, Any]:
    """Validate JSON transcript has required fields and normalize to standard shape."""
    if not isinstance(data, dict):
        raise ValidationError(f"Transcript JSON must be an object, got {type(data).__name__}")

    # Support multiple common transcript JSON shapes
    # Shape 1: {"transcript": "...", "metadata": {...}}
    if "transcript" in data:
        return data

    # Shape 2: {"text": "...", ...}
    if "text" in data:
        return {"transcript": data["text"], "metadata": {k: v for k, v in data.items() if k != "text"}}

    # Shape 3: {"segments": [...], ...} (Whisper output format)
    if "segments" in data and isinstance(data["segments"], list):
        text = " ".join(seg.get("text", "").strip() for seg in data["segments"])
        return {"transcript": text, "metadata": {k: v for k, v in data.items() if k != "segments"}}

    # Shape 4: {"conversation": [...]} (turn-by-turn format)
    if "conversation" in data and isinstance(data["conversation"], list):
        lines = []
        for turn in data["conversation"]:
            speaker = turn.get("speaker", "Speaker")
            text = turn.get("text", turn.get("message", ""))
            lines.append(f"{speaker}: {text}")
        return {"transcript": "\n".join(lines), "metadata": {k: v for k, v in data.items() if k != "conversation"}}

    raise ValidationError(
        f"Cannot parse transcript from {source}. "
        "Expected one of: 'transcript', 'text', 'segments', or 'conversation' field."
    )


def detect_input_type(file_path: str) -> str:
    """Return 'audio' or 'transcript' based on file extension."""
    ext = Path(file_path).suffix.lower()
    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return "audio"
    if ext in SUPPORTED_TRANSCRIPT_EXTENSIONS:
        return "transcript"
    raise ValidationError(f"Cannot detect input type for extension '{ext}'")

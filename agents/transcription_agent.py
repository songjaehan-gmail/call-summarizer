"""Transcription Agent — converts audio to text using Whisper or Deepgram."""

import os
from typing import Optional


def run(state: dict) -> dict:
    """
    Transcribe audio file or pass through existing transcript text.

    Reads: state["input_type"], state["raw_transcript_data"], state["metadata"]
    Writes: state["transcript"]
    """
    input_type: str = state.get("input_type", "")
    errors: list[str] = state.get("errors", [])

    # If intake already failed, skip
    if errors:
        return state

    if input_type == "transcript":
        raw = state.get("raw_transcript_data", {})
        transcript = raw.get("transcript", "")
        if not transcript:
            return {**state, "errors": errors + ["Transcription: empty transcript text"], "trace": state.get("trace", []) + ["✗ Transcription: empty transcript"]}
        words = len(transcript.split())
        return {**state, "transcript": transcript, "trace": state.get("trace", []) + [f"✓ Transcription: passed through ({words} words)"]}

    if input_type == "audio":
        backend = os.getenv("TRANSCRIPTION_BACKEND", "whisper").lower()
        try:
            if backend == "whisper":
                transcript = _transcribe_whisper(state["metadata"].source_file)
            elif backend == "deepgram":
                transcript = _transcribe_deepgram(state["metadata"].source_file)
            else:
                return {**state, "errors": errors + [f"Transcription: unknown backend '{backend}'"], "trace": state.get("trace", []) + [f"✗ Transcription: unknown backend '{backend}'"]}
            words = len(transcript.split())
            return {**state, "transcript": transcript, "trace": state.get("trace", []) + [f"✓ Transcription: {backend} ({words} words)"]}
        except Exception as e:
            return {**state, "errors": errors + [f"Transcription error: {e}"]}

    return {**state, "errors": errors + [f"Transcription: unknown input_type '{input_type}'"]}


def _transcribe_whisper(audio_path: str) -> str:
    """Transcribe audio locally using OpenAI Whisper."""
    try:
        import whisper
    except ImportError:
        raise RuntimeError(
            "whisper package not installed. Run: pip install openai-whisper"
        )

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
    return result["text"].strip()


def _transcribe_deepgram(audio_path: str) -> str:
    """Transcribe audio via Deepgram cloud API."""
    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY environment variable not set")

    try:
        from deepgram import DeepgramClient, PrerecordedOptions
    except ImportError:
        raise RuntimeError(
            "deepgram-sdk not installed. Run: pip install deepgram-sdk"
        )

    client = DeepgramClient(api_key)
    with open(audio_path, "rb") as f:
        audio_data = f.read()

    options = PrerecordedOptions(model="nova-2", smart_format=True, punctuate=True)
    response = client.listen.prerecorded.v("1").transcribe_file(
        {"buffer": audio_data}, options
    )
    return response.results.channels[0].alternatives[0].transcript

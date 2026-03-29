"""Streamlit UI — upload, analyze, and visualize call center conversations."""

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from graph.pipeline import run_pipeline
from memory import get_result, is_available, list_recent
from models.schemas import CallAnalysisResult

# ── TTS helper ────────────────────────────────────────────────────────────────
def render_transcript_audio(transcript_text: str, key: str) -> None:
    """Render a Play button that voices agent/customer turns with distinct accents."""
    if st.button("▶ Play Transcript Audio", key=key):
        with st.spinner("Rendering speaker voices..."):
            try:
                import io
                import re
                from gtts import gTTS
                from pydub import AudioSegment

                turn_pattern = re.compile(
                    r"^(agent|customer|caller|rep|representative|support|operator)[:\s]+(.+)$",
                    re.IGNORECASE,
                )
                turns = []
                for line in transcript_text.strip().splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = turn_pattern.match(line)
                    if m:
                        role = m.group(1).lower()
                        text = m.group(2).strip()
                        speaker = "agent" if role in ("agent", "rep", "representative", "support", "operator") else "customer"
                        turns.append((speaker, text))
                    else:
                        if turns:
                            turns[-1] = (turns[-1][0], turns[-1][1] + " " + line)
                        else:
                            turns.append(("agent", line))

                if not turns:
                    turns = [("agent", transcript_text)]

                voice_cfg = {
                    "agent":    {"lang": "en", "tld": "com",   "slow": False},
                    "customer": {"lang": "en", "tld": "co.uk", "slow": False},
                }
                combined = AudioSegment.empty()
                silence = AudioSegment.silent(duration=400)
                bar = st.progress(0, text="Rendering voices...")
                for i, (speaker, text) in enumerate(turns):
                    cfg = voice_cfg[speaker]
                    buf = io.BytesIO()
                    gTTS(text=text, lang=cfg["lang"], tld=cfg["tld"], slow=cfg["slow"]).write_to_fp(buf)
                    buf.seek(0)
                    combined += AudioSegment.from_mp3(buf) + silence
                    bar.progress((i + 1) / len(turns), text=f"Rendering {speaker} turn {i+1}/{len(turns)}...")
                bar.empty()

                out = io.BytesIO()
                combined.export(out, format="mp3")
                out.seek(0)
                st.audio(out, format="audio/mp3", autoplay=True)
                st.caption("🎙 Agent (US) · 🎙 Customer (UK) · " + str(len(turns)) + " turns")
            except Exception as e:
                st.error(f"TTS failed: {e}")


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Call Summarizer",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📞 Call Summarizer")
    st.markdown("**Multi-Agent Call Analysis**")
    st.divider()

    st.subheader("Configuration")
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        help="Your Anthropic API key",
    )
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    transcription_backend = st.selectbox(
        "Transcription Backend",
        ["whisper", "deepgram"],
        index=0,
        help="Whisper runs locally; Deepgram requires an API key",
    )
    os.environ["TRANSCRIPTION_BACKEND"] = transcription_backend

    st.divider()
    st.subheader("Load Sample")
    data_dir = Path(__file__).parent.parent / "data"
    transcript_dir = data_dir / "sample_transcripts"

    # Collect all samples: JSON transcripts + audio files
    transcript_files = sorted(transcript_dir.glob("*.json")) if transcript_dir.exists() else []
    audio_files = sorted(
        f for f in data_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".flac"}
    ) if data_dir.exists() else []
    all_samples = transcript_files + audio_files

    if all_samples:
        # Group by type in the selectbox labels
        def _label(f: Path) -> str:
            tag = "🎵" if f.suffix.lower() in {".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".flac"} else "📄"
            return f"{tag} {f.name}"

        options = ["— select —"] + [_label(f) for f in all_samples]
        file_map = {"— select —": None, **{_label(f): f for f in all_samples}}

        selected_label = st.selectbox("Transcripts & Audio", options=options)
        if selected_label != "— select —" and st.button("Load Sample"):
            st.session_state["sample_path"] = str(file_map[selected_label])
            st.session_state["result"] = None
            st.rerun()
    else:
        st.info("No sample files found.")

    st.divider()
    st.caption("Agent pipeline: Intake → Transcription → Summarization → QA Scoring")

# ── Main area ──────────────────────────────────────────────────────────────────
st.header("Call Analysis Dashboard")

tab_upload, tab_result, tab_history = st.tabs(["Upload & Analyze", "Results", "History"])

# Auto-switch to Results tab when a history item is loaded
if st.session_state.pop("switch_to_results", False):
    st.components.v1.html("""
    <script>
        const tabs = window.parent.document.querySelectorAll('[data-baseweb="tab"]');
        if (tabs.length > 1) tabs[1].click();
    </script>
    """, height=0)

# ── Upload tab ─────────────────────────────────────────────────────────────────
with tab_upload:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Upload File")
        uploaded_file = st.file_uploader(
            "Drop an audio file or JSON transcript",
            type=["json", "txt", "mp3", "wav", "mp4", "m4a", "ogg", "flac"],
            help="JSON transcripts are processed instantly. Audio files require Whisper.",
        )

        # Pre-filled from sample selection
        if "sample_path" in st.session_state:
            st.info(f"Sample loaded: `{Path(st.session_state['sample_path']).name}`")

        analyze_btn = st.button("Analyze Call", type="primary", use_container_width=True)

    with col_right:
        st.subheader("Preview")
        preview_content = None

        file_source = None  # "json_upload" | "txt_upload" | "audio_upload" | "sample"

        if uploaded_file:
            if uploaded_file.name.endswith(".json"):
                try:
                    raw = json.loads(uploaded_file.read())
                    uploaded_file.seek(0)
                    transcript_text = raw.get(
                        "transcript",
                        raw.get("text", str(raw.get("conversation", ""))[:500]),
                    )
                    preview_content = transcript_text[:600]
                    file_source = "json_upload"
                except Exception:
                    preview_content = "(binary or unreadable file)"
                    file_source = "json_upload"
            elif uploaded_file.name.endswith(".txt"):
                preview_content = uploaded_file.read().decode()[:600]
                uploaded_file.seek(0)
                file_source = "txt_upload"
            else:
                preview_content = None
                file_source = "audio_upload"

        elif "sample_path" in st.session_state:
            sample_path = st.session_state["sample_path"]
            sample_ext = Path(sample_path).suffix.lower()
            audio_exts = {".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".flac"}
            if sample_ext in audio_exts:
                file_source = "audio_sample"
            else:
                try:
                    with open(sample_path) as f:
                        raw = json.load(f)
                    preview_content = raw.get("transcript", "")[:600]
                    file_source = "sample"
                except Exception:
                    preview_content = "(error reading sample)"
                    file_source = "sample"

        # File type badge
        if file_source == "json_upload":
            st.success("JSON transcript — no transcription needed")
        elif file_source == "sample":
            st.success("JSON transcript (sample) — no transcription needed")
        elif file_source == "txt_upload":
            st.info("Plain text transcript")
        elif file_source in ("audio_upload", "audio_sample"):
            st.warning(f"Audio file — will be transcribed via {os.getenv('TRANSCRIPTION_BACKEND', 'whisper').title()}")

        if preview_content:
            st.text_area("Transcript preview", preview_content, height=250, disabled=True)

            # Playback button — TTS for transcript sources
            if file_source in ("json_upload", "sample", "txt_upload"):
                render_transcript_audio(preview_content, key="tts_preview")

        elif file_source == "audio_upload":
            # Play the uploaded audio file directly
            st.audio(uploaded_file, format={"mp3": "audio/mp3", "wav": "audio/wav",
                "mp4": "audio/mp4", "m4a": "audio/mp4", "ogg": "audio/ogg",
                "flac": "audio/flac"}.get(Path(uploaded_file.name).suffix.lstrip(".").lower(), "audio/wav"))
            uploaded_file.seek(0)

        elif file_source == "audio_sample":
            # Play the sample audio file directly
            sample_path = st.session_state["sample_path"]
            ext = Path(sample_path).suffix.lstrip(".").lower()
            fmt = {"mp3": "audio/mp3", "wav": "audio/wav", "mp4": "audio/mp4",
                   "m4a": "audio/mp4", "ogg": "audio/ogg", "flac": "audio/flac"}.get(ext, "audio/wav")
            with open(sample_path, "rb") as af:
                st.audio(af.read(), format=fmt)
            st.caption(f"Original recording: {Path(sample_path).name}")

        else:
            st.info("Upload a file to preview it here.")

    # ── Run pipeline ────────────────────────────────────────────────────────────
    if analyze_btn:
        if not api_key:
            st.error("Please enter your Anthropic API key in the sidebar.")
        elif not uploaded_file and "sample_path" not in st.session_state:
            st.warning("Please upload a file or load a sample transcript.")
        else:
            with st.spinner("Running agent pipeline..."):
                progress = st.progress(0, text="Intake agent...")

                # Save uploaded file to temp location
                if uploaded_file:
                    suffix = Path(uploaded_file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.read())
                        file_path = tmp.name
                else:
                    file_path = st.session_state["sample_path"]

                progress.progress(20, text="Transcription agent...")

                try:
                    result = run_pipeline(file_path)
                    progress.progress(100, text="Done!")

                    if result:
                        st.session_state["result"] = result
                        st.session_state["switch_to_results"] = True
                        st.rerun()
                    else:
                        st.error("Pipeline failed. Check that your API key is valid and the file is readable.")

                except Exception as e:
                    st.error(f"Unexpected error: {e}")
                finally:
                    progress.empty()
                    # Clean up temp file
                    if uploaded_file and Path(file_path).exists():
                        os.unlink(file_path)
                    if "sample_path" in st.session_state:
                        del st.session_state["sample_path"]

# ── Results tab ────────────────────────────────────────────────────────────────
with tab_result:
    result: CallAnalysisResult | None = st.session_state.get("result")

    if not result:
        st.info("Run an analysis first to see results here.")
    else:
        # ── Metadata row ───────────────────────────────────────────────────────
        m = result.metadata
        if not m or not result.summary or not result.qa_score:
            st.error("Result is incomplete or could not be loaded. Please re-analyze the call.")
            st.stop()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Call ID", m.call_id[:8] + "...")
        col2.metric("Duration", f"{int(m.duration_seconds)}s" if m.duration_seconds else "N/A")
        col3.metric("Agent", m.agent_id or "Unknown")
        col4.metric("Status", result.summary.resolution_status.replace("_", " ").title())

        st.divider()

        # ── QA Score gauges ───────────────────────────────────────────────────
        st.subheader("QA Scores")
        qa = result.qa_score

        score_items = [
            ("Overall",         qa.overall_score,         "Weighted average across all dimensions"),
            ("Empathy",         qa.empathy_score,         "Acknowledgement of customer feelings"),
            ("Professionalism", qa.professionalism_score, "Tone, language, and brand alignment"),
            ("Resolution",      qa.resolution_score,      "Effectiveness of issue resolution"),
            ("Communication",   qa.communication_score,   "Clarity and conciseness"),
        ]

        score_cols = st.columns(5)
        for col, (label, score, description) in zip(score_cols, score_items):
            pct = int(score * 10)
            if score >= 7:
                bar_color, text_color = "#28a745", "#155724"
                badge = "Excellent" if score >= 9 else "Good"
            elif score >= 4:
                bar_color, text_color = "#fd7e14", "#7d3b00"
                badge = "Fair"
            else:
                bar_color, text_color = "#dc3545", "#721c24"
                badge = "Poor"

            score_str = f"{score:.1f}"
            gap = 100 - pct
            col.markdown(
                "<div style='text-align:center;padding:12px 6px;border-radius:10px;background:#f8f9fa;border:1px solid #dee2e6'>"
                + f"<div style='font-size:0.78rem;font-weight:600;color:#555;margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em'>{label}</div>"
                + "<div style='position:relative;height:90px;width:90px;margin:0 auto'>"
                + "<svg viewBox='0 0 36 36' style='transform:rotate(-90deg);width:90px;height:90px'>"
                + "<circle cx='18' cy='18' r='15.9' fill='none' stroke='#e9ecef' stroke-width='3'/>"
                + f"<circle cx='18' cy='18' r='15.9' fill='none' stroke='{bar_color}' stroke-width='3' stroke-dasharray='{pct} {gap}' stroke-linecap='round'/>"
                + "</svg>"
                + "<div style='position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center'>"
                + f"<div style='font-size:1.3rem;font-weight:800;color:{text_color};line-height:1'>{score_str}</div>"
                + "<div style='font-size:0.6rem;color:#888'>/10</div>"
                + "</div></div>"
                + f"<div style='margin-top:8px;font-size:0.7rem;font-weight:700;color:{text_color};background:{bar_color}22;border-radius:20px;padding:2px 8px;display:inline-block'>{badge}</div>"
                + f"<div style='margin-top:6px;font-size:0.68rem;color:#666;line-height:1.3'>{description}</div>"
                + "</div>",
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Summary section ───────────────────────────────────────────────────
        left_col, right_col = st.columns([3, 2])

        with left_col:
            st.subheader("Summary")
            st.write(result.summary.summary)

            st.subheader("Key Points")
            for point in result.summary.key_points:
                st.markdown(f"• {point}")

            if result.summary.action_items:
                st.subheader("Action Items")
                for item in result.summary.action_items:
                    st.markdown(f"☐ {item}")

        with right_col:
            st.subheader("Tags")

            # Customer sentiment card
            sentiment = result.summary.sentiment.lower()
            _emoji = {"positive": "😊", "neutral": "😐", "negative": "😞"}.get(sentiment, "?")
            _bg    = {"positive": "#d4edda",    "neutral": "#cce5ff",    "negative": "#f8d7da"}.get(sentiment, "#eee")
            _fg    = {"positive": "#155724",    "neutral": "#004085",    "negative": "#721c24"}.get(sentiment, "#333")
            st.markdown("**Customer Sentiment**")
            st.markdown(
                "<div style=\"display:inline-block;padding:6px 16px;border-radius:20px;"
                + "background:" + _bg + ";color:" + _fg + ";font-weight:600;font-size:1rem;\">"
                + _emoji + " " + sentiment.title() + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("")
            for topic in result.summary.topics:
                st.markdown(f"`{topic}`")

            st.subheader("QA Strengths")
            for s in qa.strengths:
                st.markdown(f"✓ {s}")

            if qa.improvements:
                st.subheader("Improvements")
                for imp in qa.improvements:
                    st.markdown(f"△ {imp}")

        st.divider()

        # ── Transcript ────────────────────────────────────────────────────────
        with st.expander("Full Transcript", expanded=False):
            # Audio source → play original file; transcript source → TTS
            if result.metadata.input_type.value == "audio":
                source_path = result.metadata.source_file
                if source_path and Path(source_path).exists():
                    ext = Path(source_path).suffix.lower()
                    fmt_map = {".mp3": "audio/mp3", ".wav": "audio/wav",
                               ".mp4": "audio/mp4", ".m4a": "audio/mp4",
                               ".ogg": "audio/ogg", ".flac": "audio/flac"}
                    fmt = fmt_map.get(ext, "audio/wav")
                    with open(source_path, "rb") as af:
                        st.audio(af.read(), format=fmt)
                    st.caption(f"Original recording: {Path(source_path).name}")
                else:
                    st.warning("Original audio file not found — generating TTS instead.")
                    render_transcript_audio(result.transcript, key="tts_result")
            else:
                render_transcript_audio(result.transcript, key="tts_result")
            st.divider()
            import re
            _turn_re = re.compile(
                r"^(agent|customer|caller|rep|representative|support|operator)[:\s]+(.+)$",
                re.IGNORECASE,
            )
            lines = result.transcript.strip().splitlines()
            has_speaker_labels = any(_turn_re.match(l.strip()) for l in lines if l.strip())

            if has_speaker_labels:
                for line in lines:
                    line = line.strip()
                    if not line:
                        st.markdown("")
                        continue
                    turn_match = _turn_re.match(line)
                    if turn_match:
                        role = turn_match.group(1).lower()
                        text = turn_match.group(2).strip()
                        if role in ("agent", "rep", "representative", "support", "operator"):
                            st.markdown(
                                f'<p style="margin:2px 0"><span style="color:#1a73e8;font-weight:700;font-family:monospace">agent&gt;</span> {text}</p>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<p style="margin:2px 0"><span style="color:#e8710a;font-weight:700;font-family:monospace">customer&gt;</span> {text}</p>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(f'<p style="margin:2px 0;color:#666">{line}</p>', unsafe_allow_html=True)
            else:
                st.caption("Speaker labels not available — audio transcribed without diarization.")
                st.text(result.transcript)

        # ── QA Notes ─────────────────────────────────────────────────────────
        with st.expander("QA Evaluator Notes"):
            st.write(qa.rubric_notes)

        # ── Pipeline Trace ────────────────────────────────────────────────────
        with st.expander("Pipeline Trace & Routing", expanded=False):
            trace = result.pipeline_trace
            if not trace:
                st.info("No trace available.")
            else:
                step_colors = {"\u2713": "#28a745", "\u26a0": "#fd7e14", "\u2717": "#dc3545"}
                for i, step in enumerate(trace):
                    icon = step[0] if step else ""
                    color = step_colors.get(icon, "#6c757d")
                    label = step[2:] if len(step) > 2 else step
                    connector = "" if i == len(trace) - 1 else "<div style='margin-left:11px;border-left:2px dashed #dee2e6;height:10px'></div>"
                    st.markdown(
                        "<div style='display:flex;align-items:flex-start;gap:8px;margin:2px 0'>"
                        + f"<span style='color:{color};font-weight:700;font-size:1rem;min-width:16px'>{icon}</span>"
                        + f"<span style='font-family:monospace;font-size:0.82rem;color:#333'>{label}</span>"
                        + f"</div>{connector}",
                        unsafe_allow_html=True,
                    )

        # ── Errors (if any) ───────────────────────────────────────────────────
        if result.processing_errors:
            with st.expander(f"Errors ({len(result.processing_errors)})", expanded=True):
                for err in result.processing_errors:
                    st.error(err)

        if result.processing_warnings:
            with st.expander(f"⚠ Grounding Warnings ({len(result.processing_warnings)})", expanded=True):
                st.caption("These key points could not be directly traced to the transcript. Review manually.")
                for w in result.processing_warnings:
                    st.warning(w)
        else:
            with st.expander("✓ Grounding Check", expanded=False):
                st.success("All key points were verified against the transcript.")

        # ── Export ────────────────────────────────────────────────────────────
        st.divider()
        export_json = result.model_dump_json(indent=2)
        st.download_button(
            label="Export JSON",
            data=export_json,
            file_name=f"call_analysis_{m.call_id[:8] if m else 'unknown'}.json",
            mime="application/json",
        )

# ── History tab ───────────────────────────────────────────────────────────────
with tab_history:
    st.header("Call History")

    redis_ok = is_available()
    if not redis_ok:
        st.warning("Redis is not running. Start it with `brew services start redis` or `docker run -d -p 6379:6379 redis:alpine`")
    else:
        col_refresh, col_clear = st.columns([1, 1])
        with col_refresh:
            if st.button("Refresh", use_container_width=True):
                st.rerun()
        with col_clear:
            if st.button("Clear All", type="secondary", use_container_width=True):
                from memory import clear_all
                n = clear_all()
                st.success(f"Cleared {n} call(s).")
                st.rerun()

        records = list_recent(limit=50)
        if not records:
            st.info("No calls stored yet. Analyze a call to see it here.")
        else:
            st.caption(f"{len(records)} call(s) stored")

            for rec in records:
                call_id_short = rec["call_id"][:8]
                score = rec["overall_score"]
                score_str = f"{score:.1f}/10" if score is not None else "N/A"
                sentiment = rec["sentiment"]
                s_emoji = {"positive": "😊", "neutral": "😐", "negative": "😞"}.get(sentiment, "❓")
                status = rec["resolution_status"].replace("_", " ").title()
                source = rec["source_file"].split("/")[-1] if rec["source_file"] else "unknown"

                with st.expander(f"**{call_id_short}** — {source} — Score: {score_str} — {s_emoji} {sentiment.title()}"):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Agent", rec["agent_id"])
                    c2.metric("Customer", rec["customer_id"])
                    c3.metric("Status", status)
                    duration = rec["duration_seconds"]
                    c4.metric("Duration", f"{int(duration)}s" if duration else "N/A")

                    st.caption(f"Processed: {rec['processed_at'][:19].replace('T', ' ')}")

                    if st.button("Load Full Result", key=f"load_{rec['call_id']}"):
                        full = get_result(rec["call_id"])
                        if full:
                            st.session_state["result"] = full
                            st.session_state["switch_to_results"] = True
                            st.rerun()
                        else:
                            st.error("Could not retrieve result from Redis.")

# Agent Descriptions

The system uses 5 modular agents orchestrated by LangGraph. Each agent has a single responsibility and communicates exclusively through the shared `CallState` TypedDict.

---

## 1. Call Intake Agent
**File:** `agents/intake_agent.py`

**Responsibility:** First gate in the pipeline. Validates the input file and extracts all available metadata before any expensive operations run.

**Input:** `state["input_file"]` — path to an audio or transcript file

**Output:** `state["metadata"]` (CallMetadata), `state["input_type"]`, `state["raw_transcript_data"]`

**Input format validation:**
| Check | Detail |
|-------|--------|
| File exists | Raises `ValidationError` if missing or not a file |
| Extension whitelist | Audio: `.mp3 .wav .mp4 .m4a .ogg .flac .webm` · Transcript: `.json .txt` |
| File size limits | Audio ≤ 25MB · Transcript ≤ 5MB |
| JSON schema normalization | Accepts 4 shapes: `transcript`, `text`, `segments` (Whisper), `conversation` (turn-by-turn) |
| Empty file check | Rejects blank `.txt` files |

**Metadata extraction:**
| Field | Source |
|-------|--------|
| `call_id` | Auto-generated UUID if not provided |
| `input_type` | Detected from file extension |
| `source_file` | Resolved absolute path |
| `timestamp` | UTC time of processing |
| `duration_seconds` | JSON `metadata.duration` (optional) |
| `agent_id` | JSON `metadata.agent_id` (optional) |
| `customer_id` | JSON `metadata.customer_id` (optional) |

**On failure:** Writes to `state["errors"]` — routing agent redirects to error handler.

---

## 2. Transcription Agent
**File:** `agents/transcription_agent.py`

**Responsibility:** Convert audio to text, or pass through an existing transcript unchanged.

**Input:** `state["input_type"]`, `state["raw_transcript_data"]`, `state["metadata"]`

**Output:** `state["transcript"]` — plain text string of the full conversation

**Behavior:**
- **JSON/TXT transcript** → passes through directly, no API call
- **Audio + Whisper** → runs OpenAI Whisper `base` model locally (FP16 warnings suppressed)
- **Audio + Deepgram** → calls Deepgram cloud API with `nova-2` model

**Configuration:** `TRANSCRIPTION_BACKEND` env var (`whisper` or `deepgram`)

---

## 3. Summarization Agent
**File:** `agents/summarization_agent.py`

**Responsibility:** Produce a structured, factual, neutral summary using Claude Sonnet, then verify it with a grounding check.

**Input:** `state["transcript"]`

**Output:** `state["summary"]` (SummaryOutput), `state["warnings"]` (grounding warnings if any)

**Output fields:**
| Field | Description |
|-------|-------------|
| `summary` | 2–4 sentence neutral overview |
| `key_points` | 3–5 facts directly supported by transcript |
| `action_items` | Follow-up tasks explicitly mentioned |
| `topics` | 2–5 main subjects discussed |
| `sentiment` | Customer sentiment: `positive / neutral / negative` |
| `resolution_status` | `resolved / unresolved / escalated / follow_up_needed` |

**Ethics enforcement:**
- **Factual**: Grounding check (Claude Haiku) verifies each key point against the transcript after generation. Ungrounded points go to `state["warnings"]` — never block the pipeline
- **Balanced**: Prompt instructs Claude to use neutral language, no blame, no emotional words, refer to parties as "the agent" / "the customer" only
- **Private**: Prompt instructs Claude never to repeat personal details in output

**Model:** `claude-sonnet-4-6` (configurable via `CLAUDE_SUMMARIZATION_MODEL`)

---

## 4. Quality Scoring Agent
**File:** `agents/quality_score_agent.py`

**Responsibility:** Evaluate agent performance using a structured rubric and return scored dimensions with evidence-based notes.

**Input:** `state["transcript"]`

**Output:** `state["qa_score"]` (QAScore)

**Scoring rubric (0–10 each):**
| Dimension | Weight | Measures |
|-----------|--------|---------|
| Resolution | 35% | How effectively the customer's issue was resolved |
| Professionalism | 25% | Tone, language, brand alignment |
| Empathy | 25% | Acknowledgement of customer feelings |
| Communication | 15% | Clarity and conciseness |
| Overall | — | Weighted average |

**Additional outputs:** `strengths` (1–3 items), `improvements` (1–3 items), `rubric_notes` (scoring rationale)

**Model:** `claude-haiku-4-5-20251001` — fast and cost-efficient for structured scoring

---

## 5. Routing Agent
**File:** `agents/routing_agent.py`

**Responsibility:** Control all conditional flow — decide next node, handle failures, provide fallback when summarization fails. Contains no LLM calls.

**Routing functions:**
| Function | Decision |
|----------|----------|
| `route_after_intake` | errors → `error_handler`, else → `transcription` |
| `route_after_transcription` | errors / no transcript → `error_handler`, else → `summarization` |
| `route_after_summarization` | success → `qa_scoring`, LLM failure → `fallback_summary`, other → `error_handler` |
| `route_after_qa` | success → `END`, errors → `error_handler` |

**Special nodes:**
- `run_fallback_summary` — generates minimal `SummaryOutput` from first 500 chars of transcript when LLM fails, so QA scoring can still run
- `run_error_handler` — logs errors, sets `state["failed"] = True`, terminates gracefully

---

## State & Data Flow

```
CallState (TypedDict)
  input_file       → set by caller
  metadata         → set by intake_agent
  input_type       → set by intake_agent
  raw_transcript_data → set by intake_agent
  transcript       → set by transcription_agent
  summary          → set by summarization_agent
  qa_score         → set by quality_score_agent
  errors           → appended by any agent on failure (blocks pipeline)
  warnings         → appended by grounding check (non-blocking)
  failed           → set by error_handler
```

After pipeline completion, `run_pipeline()` assembles a `CallAnalysisResult` Pydantic model and saves it to Redis (PII-redacted, best-effort).

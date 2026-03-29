# Setup & Usage Instructions

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.12+ | |
| ffmpeg | any | Required for Whisper audio processing — `brew install ffmpeg` |
| Redis | 7+ | Optional — only needed for call history |
| Anthropic API key | — | Required for summarization and QA scoring |

---

## Local Setup

### 1. Install dependencies
```bash
cd call_summarizer_agents
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
```

Edit `.env` and set:
```
ANTHROPIC_API_KEY=your_key_here
```

Optional settings:
```
TRANSCRIPTION_BACKEND=whisper       # or: deepgram
DEEPGRAM_API_KEY=your_key_here      # only if using deepgram
CLAUDE_MODEL=claude-haiku-4-5-20251001
CLAUDE_SUMMARIZATION_MODEL=claude-sonnet-4-6
REDIS_URL=redis://localhost:6379
```

### 3. Start Redis (optional — for call history)
```bash
brew services start redis           # Mac Homebrew
docker run -d -p 6379:6379 redis:alpine   # Docker
```

### 4. Launch the app
```bash
streamlit run ui/streamlit_app.py
```

Open **http://localhost:8501**

---

## Docker Setup

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY
docker compose up
```

Starts Streamlit (port 8501) and Redis automatically. App waits for Redis health check before starting.

---

## Using the App

### Upload & Analyze Tab
1. Enter your Anthropic API key in the sidebar (or set it in `.env`)
2. Choose transcription backend: **Whisper** (local, free) or **Deepgram** (cloud, faster)
3. Upload a file or load a sample from the sidebar picker
4. Preview appears on the right:
   - JSON/text files → transcript preview + **Play Transcript Audio** button (agent US voice, customer UK voice)
   - Audio files → original audio player
5. Click **Analyze Call** — app automatically switches to the Results tab when done

### Results Tab
| Section | Description |
|---------|-------------|
| Metadata row | Call ID, duration, agent, resolution status |
| QA Score gauges | 5 circular gauges — score, Excellent/Good/Fair/Poor badge, dimension description |
| Summary | Neutral overview, key points, action items |
| Customer Sentiment | Color-coded pill: 😊 positive / 😐 neutral / 😞 negative |
| Tags | Topics covered |
| QA Strengths / Improvements | Evidence-based feedback |
| Full Transcript | Expandable — colored speaker labels (`agent>` blue, `customer>` orange) + audio playback |
| QA Evaluator Notes | Scoring rationale |
| Grounding Warnings | Key points the model could not trace to the transcript (review manually) |
| Export JSON | Download complete analysis |

### History Tab (requires Redis)
- Lists all past analyzed calls, newest first
- Each card shows: call ID, filename, QA score, sentiment, resolution status
- Click **Load Full Result** to reload any call into the Results tab

---

## Supported Input Formats

| Format | Handling |
|--------|---------|
| `.json` | Must contain `transcript`, `text`, `segments` (Whisper output), or `conversation` field |
| `.txt` | Plain text transcript |
| `.mp3` `.wav` `.mp4` `.m4a` `.ogg` `.flac` | Audio — transcribed via Whisper or Deepgram |

---

## CLI Usage

```python
import sys
sys.path.insert(0, "path/to/call_summarizer_agents")

from graph.pipeline import run_pipeline

result = run_pipeline("data/sample_transcripts/transcript_001.json")

print(result.summary.summary)
print(result.summary.key_points)
print(result.qa_score.overall_score)
print(result.processing_warnings)   # grounding warnings if any
```

---

## Transcription Backends

### Whisper (default — local, free)
- Runs entirely on your machine, no API key needed
- Downloads the `base` model (~140MB) on first use
- FP16 warnings on CPU are suppressed automatically

### Deepgram (cloud — faster)
- Requires `DEEPGRAM_API_KEY` in `.env`
- Uses `nova-2` model with smart formatting and punctuation
- Better for long recordings or batch processing

---

## Ethics Controls

| Control | Behavior |
|---------|---------|
| Grounding check | After each summary, Claude Haiku verifies key points against the transcript. Unverified points appear as Grounding Warnings in the UI — never block the pipeline |
| Balanced prompt | Summarization prompt explicitly prohibits blame, emotional language, and personal details in output |
| PII redaction | Before saving to Redis, transcript and summary text are scrubbed of names, emails, phones, card numbers, account IDs, addresses |

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `whisper package not installed` | `pip install openai-whisper` |
| `ANTHROPIC_API_KEY not set` | Add key to `.env` or sidebar |
| `Redis not available` | Start Redis or ignore — app works without it |
| `ffmpeg not found` | `brew install ffmpeg` (Mac) or `apt install ffmpeg` (Linux) |
| Audio file too large | Max 25MB — compress or trim |
| JSON parse error | Ensure JSON has `transcript`, `text`, `segments`, or `conversation` field |
| Grounding warnings | Review flagged key points — they may be inferences not in the transcript |
| Result incomplete after history load | Re-analyze the call — stored result may be from before a schema update |

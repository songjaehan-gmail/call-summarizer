# Call Summarizer Agents — Submission README

## Project Overview

A modular multi-agent AI system that converts raw call center data (audio recordings or JSON transcripts) into structured summaries and quality assurance scores. Built for scale — processes calls consistently without manual effort.

## Business Problem Solved

Call center managers spend hours manually reviewing calls and writing QA reports. This system automates:
- Transcript generation from audio (Whisper / Deepgram)
- Structured call summaries (key points, action items, topics, resolution status)
- QA scoring across empathy, professionalism, resolution, and communication
- Call history retention and retrieval via Redis
- Ethics enforcement: factual grounding, balanced language, PII redaction

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph (state machine) |
| Language Models | Claude Sonnet 4.6 (summarization), Claude Haiku 4.5 (QA scoring + grounding check) |
| Transcription | OpenAI Whisper (local) / Deepgram (cloud) |
| Data Validation | Pydantic v2 |
| Memory Layer | Redis (optional) |
| UI | Streamlit |
| TTS Playback | gTTS + pydub (per-speaker voices) |
| PII Redaction | scrubadub + custom regex |
| Containerization | Docker + Compose |

## How to Run

### Prerequisites
- Python 3.12+
- ffmpeg (`brew install ffmpeg`)
- Redis — optional (`brew services start redis`)
- Anthropic API key

### Setup
```bash
cd call_summarizer_agents
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501

### Docker
```bash
cp .env.example .env
docker compose up
```

## Sample Data

**25 total samples** across 19 JSON transcripts + 6 audio files:

Industries covered: Banking (fraud), Airlines, Healthcare (billing), Utilities, Hotels, E-commerce, ISP, Insurance, SaaS, Roadside Assistance, EdTech, Pharmacy, Fitness

## UI Features

| Feature | Description |
|---------|-------------|
| Upload & Analyze | Drag-and-drop audio or JSON transcript |
| Sample picker | Sidebar loads any of the 25 samples |
| Audio preview | Plays original audio for audio files |
| TTS playback | Reads JSON transcripts aloud — agent (US voice) vs customer (UK voice) |
| Auto-switch | Automatically moves to Results tab when analysis completes |
| QA gauge charts | Circular SVG gauges with score, badge (Excellent/Good/Fair/Poor), and description |
| Customer sentiment | Color-coded pill badge (😊 positive / 😐 neutral / 😞 negative) |
| Speaker labels | Transcript rendered with colored `agent>` (blue) and `customer>` (orange) prefixes |
| Results playback | Original audio or TTS depending on source |
| History tab | Past calls from Redis — click to reload into Results tab |
| Export | Download full analysis as JSON |

## Ethics & Safety

| Measure | Implementation |
|---------|---------------|
| Factual | Grounding check (Claude Haiku) verifies every key point against the transcript after summarization |
| Balanced | Prompt-enforced neutrality — no blame, no emotional language, parties referred to as "the agent" / "the customer" |
| Private | PII redacted before Redis storage — names, emails, phones, card numbers, account IDs, addresses (scrubadub + regex) |

## Project Structure

```
call_summarizer_agents/
├── agents/             # 5 modular agents
├── graph/              # LangGraph pipeline
├── models/             # Pydantic schemas
├── memory/             # Redis persistence + PII redaction
├── ui/                 # Streamlit dashboard
├── utils/              # Validation + PII redactor
├── data/               # 19 JSON transcripts + 6 audio files
├── config/             # MCP model routing config
└── output_doc/         # Submission documentation
```

## Evaluation Checklist

| Criterion | Weight | Implementation |
|-----------|--------|---------------|
| Functionality | 35% | Audio/JSON → Transcription → Summary + QA Score, end-to-end |
| Agent Design | 25% | 5 modular agents with LangGraph state machine, routing, fallback |
| User Experience | 15% | Streamlit with gauges, sentiment badge, speaker labels, TTS, auto-tab |
| Routing & Fallback | 15% | Fallback summary on LLM failure, error handler, Redis optional |
| Documentation | 10% | README, agent descriptions, prompts, instructions, architecture doc |

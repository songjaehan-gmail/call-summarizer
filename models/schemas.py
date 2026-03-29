"""Pydantic models for structured LLM outputs."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class InputType(str, Enum):
    AUDIO = "audio"
    TRANSCRIPT = "transcript"


class CallMetadata(BaseModel):
    call_id: str
    input_type: InputType
    duration_seconds: Optional[float] = None
    timestamp: Optional[datetime] = None
    agent_id: Optional[str] = None
    customer_id: Optional[str] = None
    source_file: Optional[str] = None


class SummaryOutput(BaseModel):
    summary: str = Field(description="2-4 sentence summary of the call")
    key_points: list[str] = Field(description="3-5 key points discussed")
    action_items: list[str] = Field(description="Follow-up actions required")
    topics: list[str] = Field(description="Main topics covered in the call")
    sentiment: str = Field(description="Overall sentiment: positive | neutral | negative")
    resolution_status: str = Field(description="resolved | unresolved | escalated | follow_up_needed")


class QAScore(BaseModel):
    empathy_score: float = Field(ge=0, le=10, description="Agent empathy and understanding (0-10)")
    professionalism_score: float = Field(ge=0, le=10, description="Professional tone and language (0-10)")
    resolution_score: float = Field(ge=0, le=10, description="Problem resolution effectiveness (0-10)")
    communication_score: float = Field(ge=0, le=10, description="Clarity and communication quality (0-10)")
    overall_score: float = Field(ge=0, le=10, description="Weighted overall QA score (0-10)")
    strengths: list[str] = Field(description="Notable positive behaviors")
    improvements: list[str] = Field(description="Areas needing improvement")
    rubric_notes: str = Field(description="Evaluator notes on scoring rationale")


class CallAnalysisResult(BaseModel):
    metadata: CallMetadata
    transcript: str
    summary: SummaryOutput
    qa_score: QAScore
    processing_errors: list[str] = Field(default_factory=list)
    processing_warnings: list[str] = Field(default_factory=list)
    pipeline_trace: list[str] = Field(default_factory=list)
    processed_at: datetime = Field(default_factory=datetime.utcnow)

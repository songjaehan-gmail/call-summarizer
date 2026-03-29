"""PII redaction — scrub sensitive data before persisting to storage."""

import re


# Regex patterns for common PII not caught by scrubadub
_PATTERNS = [
    # Credit / debit card numbers (13-16 digits, optional separators)
    (re.compile(r"\b(?:\d[ -]?){13,15}\d\b"), "[CARD]"),
    # Account / member IDs like ACC-1234, NCT-8812-44, HLT-332-8812
    (re.compile(r"\b[A-Z]{2,6}[-–]\d{2,6}(?:[-–]\d{2,6})*\b"), "[ACCOUNT_ID]"),
    # Confirmation / order numbers like ORD-558821, CXL-FIT-44821
    (re.compile(r"\b(?:ORD|CLM|CXL|REF|SKY|LSR|QS|FB|LSR|VET)[-–]\w+(?:[-–]\w+)*\b", re.IGNORECASE), "[REF_NUM]"),
    # US phone numbers
    (re.compile(r"\b(?:\+1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[PHONE]"),
    # Email addresses
    (re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"), "[EMAIL]"),
    # SSN
    (re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b"), "[SSN]"),
    # Date of birth patterns like "July 9th, 1979" or "March 12, 1985"
    (re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b", re.IGNORECASE), "[DOB]"),
    # Addresses: number + street name
    (re.compile(r"\b\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St|Avenue|Ave|Drive|Dr|Road|Rd|Lane|Ln|Boulevard|Blvd|Way|Court|Ct|Place|Pl)\b"), "[ADDRESS]"),
]


def redact(text: str) -> str:
    """Apply regex-based PII redaction to a string."""
    # scrubadub handles names and emails
    try:
        import scrubadub
        text = scrubadub.clean(text)
    except Exception:
        pass

    # Apply custom patterns
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)

    return text


def redact_result(result_dict: dict) -> dict:
    """
    Redact PII from a CallAnalysisResult dict before storing.
    Redacts: transcript, summary text, key points, action items, QA notes.
    Does NOT redact metadata fields (call_id, agent_id, customer_id) —
    these are internal IDs, not personal data.
    """
    import copy
    d = copy.deepcopy(result_dict)

    # Redact transcript
    if "transcript" in d:
        d["transcript"] = redact(d["transcript"])

    # Redact summary fields
    summary = d.get("summary", {})
    if summary:
        summary["summary"] = redact(summary.get("summary", ""))
        summary["key_points"] = [redact(p) for p in summary.get("key_points", [])]
        summary["action_items"] = [redact(i) for i in summary.get("action_items", [])]

    # Redact QA notes
    qa = d.get("qa_score", {})
    if qa:
        qa["rubric_notes"] = redact(qa.get("rubric_notes", ""))
        qa["strengths"] = [redact(s) for s in qa.get("strengths", [])]
        qa["improvements"] = [redact(i) for i in qa.get("improvements", [])]

    return d

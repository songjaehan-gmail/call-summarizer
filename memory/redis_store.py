"""Redis memory layer — persist and retrieve call analysis results."""

import json
import os
from typing import Optional

import redis

from models.schemas import CallAnalysisResult

_CALL_KEY = "call:{call_id}"
_INDEX_KEY = "calls:index"
_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days


def _client() -> redis.Redis:
    url = os.getenv("REDIS_URL", "redis://localhost:6379")
    return redis.from_url(url, decode_responses=True)


def is_available() -> bool:
    """Return True if Redis is reachable."""
    try:
        _client().ping()
        return True
    except Exception:
        return False


def save_result(result: CallAnalysisResult) -> None:
    """Persist a CallAnalysisResult to Redis with PII redacted."""
    import json as _json
    from utils.pii_redactor import redact_result

    r = _client()
    call_id = result.metadata.call_id
    key = _CALL_KEY.format(call_id=call_id)

    # Redact PII before storing
    raw_dict = _json.loads(result.model_dump_json())
    redacted_dict = redact_result(raw_dict)

    r.set(key, _json.dumps(redacted_dict), ex=_TTL_SECONDS)
    score = result.processed_at.timestamp()
    r.zadd(_INDEX_KEY, {call_id: score})
    r.expire(_INDEX_KEY, _TTL_SECONDS)


def get_result(call_id: str) -> Optional[CallAnalysisResult]:
    """Retrieve a single result by call_id. Returns None if not found."""
    r = _client()
    raw = r.get(_CALL_KEY.format(call_id=call_id))
    if not raw:
        return None
    return CallAnalysisResult.model_validate_json(raw)


def list_recent(limit: int = 20) -> list[dict]:
    """Return metadata for the most recent calls (newest first)."""
    r = _client()
    call_ids = r.zrevrange(_INDEX_KEY, 0, limit - 1)
    results = []
    for call_id in call_ids:
        raw = r.get(_CALL_KEY.format(call_id=call_id))
        if not raw:
            continue
        data = json.loads(raw)
        meta = data.get("metadata", {})
        summary = data.get("summary", {})
        qa = data.get("qa_score", {})
        results.append({
            "call_id": call_id,
            "source_file": meta.get("source_file", ""),
            "agent_id": meta.get("agent_id", "—"),
            "customer_id": meta.get("customer_id", "—"),
            "duration_seconds": meta.get("duration_seconds"),
            "resolution_status": summary.get("resolution_status", "—"),
            "sentiment": summary.get("sentiment", "—"),
            "overall_score": qa.get("overall_score"),
            "processed_at": data.get("processed_at", ""),
        })
    return results


def delete_result(call_id: str) -> None:
    """Remove a call result from Redis."""
    r = _client()
    r.delete(_CALL_KEY.format(call_id=call_id))
    r.zrem(_INDEX_KEY, call_id)


def clear_all() -> int:
    """Delete all stored call results. Returns count deleted."""
    r = _client()
    call_ids = r.zrange(_INDEX_KEY, 0, -1)
    keys = [_CALL_KEY.format(call_id=cid) for cid in call_ids]
    if keys:
        r.delete(*keys)
    r.delete(_INDEX_KEY)
    return len(keys)

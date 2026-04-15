"""Utilities for detecting and recovering JSON-like translation payload artifacts."""

from __future__ import annotations

import json
import re

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.IGNORECASE | re.DOTALL)
_BODY_STR_RE = re.compile(r'"body"\s*:\s*"((?:\\.|[^"\\])*)"', re.DOTALL)
_SUMMARY_STR_RE = re.compile(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)"', re.DOTALL)
_BODY_START_RE = re.compile(r'"body"\s*:\s*', re.DOTALL)
_NEXT_KEY_RE = re.compile(r',\s*"(?:summary|title)"\s*:', re.DOTALL)


def _strip_fence(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    match = _JSON_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def _decode_json_string_fragment(fragment: str) -> str:
    if not fragment:
        return ""

    try:
        return json.loads(f'"{fragment}"')
    except Exception:
        # Conservative fallback for malformed escapes.
        return (
            fragment
            .replace(r"\\n", "\n")
            .replace(r"\\r", "\r")
            .replace(r"\\t", "\t")
            .replace(r'\\"', '"')
            .replace(r"\\\\", "\\")
        )


def is_json_like_translation(text: str) -> bool:
    """Return True when translation text appears to be a JSON payload artifact."""
    normalized = _strip_fence(text)
    if not normalized:
        return False

    head = normalized[:1200]
    if head.startswith("{") and '"body"' in head:
        return True
    if normalized.lower().startswith("```json"):
        return True
    if re.match(r"^\s*\{\s*\"body\"\s*:", head, re.DOTALL):
        return True
    return False


def unwrap_json_like_translation(raw_text: str) -> tuple[str, str, bool, str]:
    """Recover body/summary from JSON-like malformed output.

    Returns: (body, summary, changed, mode)
    """
    original = raw_text or ""
    text = _strip_fence(original)
    if not text:
        return original, "", False, ""

    # 1) Proper JSON object.
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("body"), str):
                body = parsed.get("body", "").strip()
                summary = parsed.get("summary", "")
                summary = summary.strip() if isinstance(summary, str) else ""
                if body:
                    changed = body.strip() != original.strip()
                    return body, summary, changed, "json_object"
        except Exception:
            pass

    # 2) Complete body/summary string fields present but envelope malformed.
    body_match = _BODY_STR_RE.search(text)
    summary_match = _SUMMARY_STR_RE.search(text)
    if body_match:
        body = _decode_json_string_fragment(body_match.group(1)).strip()
        summary = ""
        if summary_match:
            summary = _decode_json_string_fragment(summary_match.group(1)).strip()
        if body:
            changed = body.strip() != original.strip()
            return body, summary, changed, "json_string_fields"

    # 3) Partial JSON payload: salvage everything after "body":
    start_match = _BODY_START_RE.search(text)
    if start_match:
        tail = text[start_match.end() :].lstrip()
        if tail.startswith('"'):
            tail = tail[1:]

        next_key = _NEXT_KEY_RE.search(tail)
        candidate = tail[: next_key.start()] if next_key else tail
        candidate = candidate.rstrip().rstrip("}").rstrip()
        if candidate.endswith('"'):
            candidate = candidate[:-1]

        body = _decode_json_string_fragment(candidate).strip()
        if body and len(body) >= 8:
            changed = body.strip() != original.strip()
            return body, "", changed, "partial_body_field"

    return original, "", False, ""

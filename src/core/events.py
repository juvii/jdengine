"""Lightweight async event bus for decoupling pipeline from UI.

KEPT for Phase 4 (UI layer). Maps to SillyTavern's EventEmitter pattern
(90+ event types in ST's events.js). JDEngine's9events are a solid foundation
that will expand as the UI and plugin system are built out.

Usage:
    bus = EventBus()
    bus.on("chapter_translated", my_handler)
    await bus.emit("chapter_translated", novel_id=1, chapter_num=5)
"""

import asyncio
import logging
from collections import defaultdict
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)

Callback = Callable[..., Coroutine[Any, Any, None]] | Callable[..., None]


class EventBus:
    """Simple pub/sub event bus supporting both sync and async handlers."""

    def __init__(self):
        self._handlers: dict[str, list[Callback]] = defaultdict(list)

    def on(self, event: str, handler: Callback) -> None:
        """Subscribe a handler to an event."""
        self._handlers[event].append(handler)

    def off(self, event: str, handler: Callback) -> None:
        """Unsubscribe a handler from an event."""
        try:
            self._handlers[event].remove(handler)
        except ValueError:
            pass

    async def emit(self, event: str, **kwargs) -> None:
        """Emit an event, calling all registered handlers."""
        for handler in self._handlers.get(event, []):
            try:
                result = handler(**kwargs)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception("Error in event handler for %r", event)


# Singleton instance
bus = EventBus()

# Event name constants
CHAPTER_SCRAPED = "chapter_scraped"
CHAPTER_TRANSLATED = "chapter_translated"
GLOSSARY_UPDATED = "glossary_updated"
PIPELINE_PROGRESS = "pipeline_progress"
PIPELINE_ERROR = "pipeline_error"
PIPELINE_PAUSED = "pipeline_paused"
PIPELINE_RESUMED = "pipeline_resumed"
PIPELINE_COMPLETE = "pipeline_complete"
NOVEL_ADDED = "novel_added"
EXTRACTION_PROGRESS = "extraction_progress"
EXTRACTION_STAGE1_PROGRESS = "extraction_stage1_progress"
EXTRACTION_STAGE2_PROGRESS = "extraction_stage2_progress"
POSTPROCESS_STARTED = "postprocess_started"
POSTPROCESS_PROGRESS = "postprocess_progress"
POSTPROCESS_ISSUES_UPDATED = "postprocess_issues_updated"
POSTPROCESS_RERUN_STARTED = "postprocess_rerun_started"
POSTPROCESS_RERUN_RESULT = "postprocess_rerun_result"
POSTPROCESS_COMPLETE = "postprocess_complete"
POSTPROCESS_ERROR = "postprocess_error"
SUMMARY_PROGRESS = "summary_progress"
ARC_SUMMARY_PROGRESS = "arc_summary_progress"

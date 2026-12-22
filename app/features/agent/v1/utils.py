import functools
import time

import structlog
from langchain_core.messages import BaseMessage
from langgraph.config import get_stream_writer

from app.features.agent.v1.state import (
    GraphState,
)

logger = structlog.get_logger()


def log_node_status(message: str):
    """Global helper to emit graph status messages."""
    try:
        writer = get_stream_writer()
        if writer:
            writer(message)
    except Exception:
        logger.exception("Error getting Langgraph stream writer")


def log_node_latency(step_name: str):
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(state: GraphState, *args, **kwargs):
            start = time.perf_counter()
            result = await func(state, *args, **kwargs)
            duration = round(time.perf_counter() - start, 3)

            result["latencies_per_node"] = [{step_name: duration}]
            return result

        return wrapper

    return decorator


def format_message_history(messages: list[BaseMessage]) -> str:
    """Formats conversation turns into readable 'Role: content' lines."""
    return "\n".join(
        f"{msg.type.capitalize()}: {msg.content}" for msg in messages if msg.content
    )

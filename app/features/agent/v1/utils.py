import functools
import time
from collections.abc import Callable

import structlog
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import BaseMessage
from langgraph.config import get_stream_writer

from app.features.agent.v1.schemas import ModelTokenUsage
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


def log_node_latency_and_token_use(func: Callable):
    """Measures and stores node latency and token use in GraphState"""

    @functools.wraps(func)
    async def wrapper(state: GraphState, *args, **kwargs):
        start = time.perf_counter()

        with get_usage_metadata_callback() as node_cb:
            result = await func(state, *args, **kwargs)

        duration = round(time.perf_counter() - start, 3)

        updates = dict(result) if isinstance(result, dict) else {}
        updates["latencies_per_node"] = [{func.__name__: duration}]

        if node_cb.usage_metadata:
            node_usage = sum(
                (
                    ModelTokenUsage.from_stats(stats)
                    for stats in node_cb.usage_metadata.values()
                ),
                start=ModelTokenUsage(),
            )
            updates["token_usage_per_node"] = {func.__name__: node_usage}

        return updates

    return wrapper


def format_message_history(messages: list[BaseMessage]) -> str:
    """Formats conversation turns into readable 'Role: content' lines."""
    return "\n".join(
        f"{msg.type.capitalize()}: {msg.content}" for msg in messages if msg.content
    )

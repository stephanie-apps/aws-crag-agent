import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Literal

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from app.features.agent.v1.nodes import nodes
from app.features.agent.v1.routers import (
    code_validator_router,
    intent_router,
    is_input_safe_router,
    is_output_safe_router,
    web_search_fallback_router,
    web_search_router,
)
from app.features.agent.v1.schemas import (
    AgentLatency,
    AgentResponse,
    AgentResponseMetadata,
    AgentTokenUsage,
    ModelTokenUsage,
)
from app.features.agent.v1.state import GraphState


def create_workflow(
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    graph = StateGraph(GraphState)

    for node in nodes:
        graph.add_node(node)

    graph.add_edge(START, "input_guardrail_node")
    graph.add_conditional_edges("input_guardrail_node", is_input_safe_router)
    graph.add_conditional_edges("intent_classifier_node", intent_router)
    graph.add_edge("query_rewriter_node", "retriever_node")
    graph.add_conditional_edges("retriever_node", web_search_fallback_router)
    graph.add_edge("code_generator_node", "code_validator_node")
    graph.add_conditional_edges(
        "code_validator_node",
        code_validator_router,
    )
    graph.add_conditional_edges("web_search_node", web_search_router)
    graph.add_edge("generator_node", "output_guardrail_node")
    graph.add_conditional_edges("output_guardrail_node", is_output_safe_router)
    graph.add_edge("fallback_node", END)

    return graph.compile(checkpointer=checkpointer)


async def invoke_agent(
    user_question: str,
    session_id: uuid.UUID,
    workflow: CompiledStateGraph,
    callbacks: list[Any] | None = None,
    return_state: bool = False,
    return_metadata: bool = False,
) -> AgentResponse:
    config: RunnableConfig = {
        "configurable": {"thread_id": str(session_id)},
    }
    if callbacks:
        config["callbacks"] = callbacks

    inputs: Any = {
        "user_question": user_question,
        "messages": [HumanMessage(content=user_question)],
        "generated_code_err_feedback": None,
        "code_generation_retry_count": 0,
        "latencies_per_node": Overwrite([]),
    }

    start_time = time.perf_counter()

    with get_usage_metadata_callback() as cb:
        response = await workflow.ainvoke(input=inputs, config=config)

    latency = round(time.perf_counter() - start_time, 3)

    metadata = None
    if return_metadata:
        usage_by_model = {
            model_name: ModelTokenUsage(
                input_tokens=stats.get("input_tokens", 0),
                output_tokens=stats.get("output_tokens", 0),
                total_tokens=stats.get("total_tokens", 0),
            )
            for model_name, stats in cb.usage_metadata.items()
        }

        latency_seconds = AgentLatency(
            total_latency=latency,
            latencies_per_node=response["latencies_per_node"],
        )

        token_usage = AgentTokenUsage(
            total_input_tokens=sum(u.input_tokens for u in usage_by_model.values()),
            total_output_tokens=sum(u.output_tokens for u in usage_by_model.values()),
            total_tokens=sum(u.total_tokens for u in usage_by_model.values()),
            usage_by_model=usage_by_model,
        )

        metadata = AgentResponseMetadata(
            latency_seconds=latency_seconds, token_usage=token_usage
        )

    return AgentResponse(
        answer=response["messages"][-1].content,
        sources=response.get("documents_with_sources", []),
        state=response if return_state else None,
        metadata=metadata,
    )


async def stream_agent(
    user_question: str,
    session_id: uuid.UUID,
    workflow: CompiledStateGraph,
    callbacks: list[Any] | None = None,
    with_status: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    config: RunnableConfig = {
        "configurable": {"thread_id": str(session_id)},
    }
    if callbacks:
        config["callbacks"] = callbacks

    inputs: Any = {
        "user_question": user_question,
        "messages": [HumanMessage(content=user_question)],
        "generated_code_err_feedback": None,
        "code_generation_retry_count": 0,
        "latencies_per_node": Overwrite([]),
    }

    stream_modes: list[
        Literal[
            "values",
            "updates",
            "checkpoints",
            "tasks",
            "debug",
            "messages",
            "custom",
        ]
    ] = ["messages", "updates"]
    if with_status:
        stream_modes.append("custom")

    RESPONSE_NODE_NAMES = ("generator_node", "fallback_node")

    async for chunk_type, chunk_data in workflow.astream(
        input=inputs,
        config=config,
        stream_mode=stream_modes,
    ):
        if chunk_type == "messages" and isinstance(chunk_data, tuple):
            msg, metadata = chunk_data

            if (
                metadata.get("langgraph_node") in RESPONSE_NODE_NAMES
                and isinstance(msg, AIMessageChunk)
                and msg.content
            ):
                text = ""
                if isinstance(msg.content, str):
                    text = msg.content
                elif isinstance(msg.content, list):
                    text = "".join(
                        block.get("text", "")
                        for block in msg.content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )

                if text:
                    yield {"type": "token", "content": text}

        elif chunk_type == "updates" and isinstance(chunk_data, dict):
            for node_output in chunk_data.values():
                if (
                    isinstance(node_output, dict)
                    and "documents_with_sources" in node_output
                ):
                    yield {
                        "type": "sources",
                        "content": node_output["documents_with_sources"],
                    }

            if "fallback_node" in chunk_data:
                node_output = chunk_data["fallback_node"]
                fallback_text = node_output.get("synthesis_response")
                if fallback_text:
                    yield {"type": "token", "content": fallback_text}

        elif chunk_type == "custom":
            yield {"type": "status", "content": str(chunk_data)}

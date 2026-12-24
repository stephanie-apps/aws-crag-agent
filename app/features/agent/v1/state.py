import operator
from typing import Annotated

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.features.agent.v1.schemas import (
    DocumentWithSource,
    ModelTokenUsage,
    OutputFeedback,
    UserIntent,
)


def add_node_token_usage(
    current_usage: dict[str, ModelTokenUsage], new_usage: dict[str, ModelTokenUsage]
) -> dict[str, ModelTokenUsage]:
    updated_usage = dict(current_usage)
    for node_name, usage in new_usage.items():
        updated_usage[node_name] = (
            updated_usage[node_name] + usage if node_name in updated_usage else usage
        )
    return updated_usage


class GraphState(BaseModel):
    user_question: str
    is_input_safe: bool | None = None
    intent: UserIntent | None = None
    intent_reason: str | None = None
    rewritten_user_question: str | None = None
    is_retrieval_sufficient: bool | None = None
    retrieval_results: str | None = None
    documents_with_sources: list[DocumentWithSource] | None = None
    web_search_results: str | None = None
    synthesis_response: str | None = None
    generated_code: str | None = None
    generated_code_err_feedback: str | None = None
    code_generation_retry_count: int = 0
    is_output_safe: bool | None = None
    generation_retry_count: int = 0
    output_guardrail_feedback: list[OutputFeedback] | None = None
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    latencies_per_node: Annotated[list[dict[str, float]], operator.add]
    token_usage_per_node: Annotated[dict[str, ModelTokenUsage], add_node_token_usage]

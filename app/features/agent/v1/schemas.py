from enum import StrEnum, auto
from typing import Any, Literal

from pydantic import BaseModel, Field


class UserIntent(StrEnum):
    GENERAL = auto()
    ERROR_DIAGNOSIS = auto()
    PROVISIONING = auto()
    OUT_OF_SCOPE = auto()


class IntentSchema(BaseModel):
    intent: UserIntent = Field(
        description="The primary intent category of the user prompt."
        "ERROR_DIAGNOSIS- AWS EC2 questions related to error diagnosis"
        "PROVISIONING- AWS EC2 questions non related to error diagnosis"
        "general- This includes pleasantries and greetings only"
        "out_of_scope- User query is unrelated to the AWS EC2 domain"
    )
    reason: str = Field(description="Reason for the classification category selected")


class DocumentWithSource(BaseModel):
    index: int
    source_type: Literal["pdf", "web"]
    content: str
    file: str


class ModelTokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AgentResponseMetadata(BaseModel):
    latency_seconds: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    usage_by_model: dict[str, ModelTokenUsage] = Field(default_factory=dict)
    latencies_per_node: list[dict[str, float]]


class AgentResponse(BaseModel):
    answer: str
    sources: list[DocumentWithSource] = Field(default_factory=list)
    state: dict[str, Any] | None = None
    metadata: AgentResponseMetadata | None = None


class RewrittenQueryOutput(BaseModel):
    rag_query: str = Field(
        description="Optimized keyword string explicitly tuned for semantic matching inside a local vector database."
    )
    web_search_query: str = Field(
        description="Concise keyword query optimized for fetching current, real-time data from an open internet search engine."
    )


class OutputFeedback(BaseModel):
    guardrail: str
    reason: str

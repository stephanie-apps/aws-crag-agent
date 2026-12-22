from langgraph.graph import END

from app.features.agent.v1.schemas import UserIntent
from app.features.agent.v1.state import GraphState


def is_input_safe_router(state: GraphState):
    if state.is_input_safe:
        return "intent_classifier_node"
    else:
        return "fallback_node"


def intent_router(state: GraphState):
    if state.intent == UserIntent.GENERAL:
        return "generator_node"
    elif state.intent in (UserIntent.ERROR_DIAGNOSIS, UserIntent.PROVISIONING):
        return "query_rewriter_node"
    else:
        return "fallback_node"


def code_validator_router(state: GraphState) -> str:
    if state.generated_code_err_feedback and state.code_generation_retry_count < 3:
        return "code_generator_node"
    return "generator_node"


def web_search_fallback_router(state: GraphState):
    if state.is_retrieval_sufficient:
        if state.intent == UserIntent.PROVISIONING:
            return "code_generator_node"
        return "generator_node"
    else:
        return "web_search_node"


def web_search_router(state: GraphState):
    if state.intent == UserIntent.PROVISIONING:
        return "code_generator_node"
    return "generator_node"


def is_output_safe_router(state: GraphState):
    if state.is_output_safe:
        return END
    else:
        return "generator_node"

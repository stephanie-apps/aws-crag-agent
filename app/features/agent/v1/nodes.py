"""Node implementations used by the agent StateGraph."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from llm_guard import scan_output, scan_prompt

from app.features.agent.v1.guardrails import input_scanners, output_scanners
from app.features.agent.v1.llm import create_llm_client
from app.features.agent.v1.prompts.prompt_loader import get_prompt_content
from app.features.agent.v1.schemas import IntentSchema, OutputFeedback
from app.features.agent.v1.state import (
    GraphState,
)
from app.features.agent.v1.tools import retriever_tool, web_search_tool
from app.features.agent.v1.utils import log_node_latency, log_node_status


@log_node_latency("intent_classifier")
async def intent_classifier_node(state: GraphState):
    """Classify the user's intent as one of the UserIntent Enum values."""

    prompt_input = {"user_question": state.user_question}

    prompt_content = get_prompt_content(
        prompt_name="intent_classifier", variables=prompt_input
    )
    llm = create_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    structured_llm = llm.with_structured_output(IntentSchema)
    response = await structured_llm.ainvoke(messages)
    return {"intent": response.intent}


@log_node_latency("query_rewriter")
async def query_rewriter_node(state: GraphState):
    log_node_status("Optimizing query for RAG")

    prompt_input = {
        "user_question": state.user_question,
        "message_history": state.messages,
    }

    prompt_content = get_prompt_content(
        prompt_name="query_rewriter", variables=prompt_input
    )
    llm = create_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    generator_chain = llm | StrOutputParser()
    response = await generator_chain.ainvoke(messages)
    return {"rewritten_user_question": response}


@log_node_latency("generator")
async def generator_node(state: GraphState):
    """Synthesizes tool outputs to generate the assistant's response."""
    log_node_status("Generating response")
    prompt_input = {
        "user_question": state.user_question,
        "message_history": state.messages,
        "retrieval_results": state.retrieval_results,
        "web_search_results": state.web_search_results,
        "feedback": state.output_guardrail_feedback,
    }

    prompt_content = get_prompt_content(
        prompt_name="synthesis_generator", variables=prompt_input
    )
    llm = create_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    generator_chain = llm | StrOutputParser()
    response = await generator_chain.ainvoke(messages)
    return {"synthesis_response": response, "messages": [AIMessage(content=response)]}


@log_node_latency("retriever")
async def retriever_node(state: GraphState):
    log_node_status("Performing RAG lookup")
    documents_with_sources, documents_with_sources_formatted_str = await retriever_tool(
        state.rewritten_user_question or ""
    )
    return {
        "retrieval_results": documents_with_sources_formatted_str,
        "documents_with_sources": documents_with_sources,
        "is_retrieval_sufficient": bool(documents_with_sources_formatted_str),
    }


@log_node_latency("web_search")
async def web_search_node(state: GraphState):
    log_node_status("Performing Web Search")
    documents_with_sources, combined_web_context = await web_search_tool(
        state.rewritten_user_question or ""
    )
    return {
        "web_search_results": combined_web_context,
        "documents_with_sources": documents_with_sources,
    }


@log_node_latency("input_guardrail")
async def input_guardrail_node(state: GraphState):
    """Input guardrail node that validates user input."""
    log_node_status("Verifying safety")

    sanitized_prompt, results_valid, _ = await asyncio.to_thread(
        scan_prompt, input_scanners, state.user_question, fail_fast=True
    )

    is_input_safe = all(results_valid.values())

    return {"is_input_safe": is_input_safe, "user_question": sanitized_prompt}


@log_node_latency("output_guardrail")
async def output_guardrail_node(state: GraphState):
    """Output guardrail node that checks model output safety."""
    log_node_status("Verifying AI safety")
    is_output_safe = True

    sanitized_response, results_valid, out_score = await asyncio.to_thread(
        scan_output,
        output_scanners,
        state.user_question,
        state.synthesis_response,
        fail_fast=True,
    )

    feedbacks = []
    for scanner_name, is_valid in results_valid.items():
        if not is_valid:
            score = out_score.get(scanner_name, 1.0)

            feedbacks.append(
                OutputFeedback(
                    guardrail=scanner_name,
                    reason=(
                        f"Output blocked by {scanner_name} (risk score: {score:.2f})."
                    ),
                )
            )

    return {
        "is_output_safe": is_output_safe,
        "synthesis_response": sanitized_response,
        "output_guardrail_feedback": feedbacks,
    }


@log_node_latency("fallback_node")
async def fallback_node(state: GraphState):
    """
    Handles out-of-scope queries and unsafe user inputs.
    Returns a standardized polite refusal and guidance message.
    """
    FALLBACK_MESSAGE: str = "Your query is currently outside my capabilities, however, I can provide assistance with AWS EC2 code provisioning, validation and error diagnosis."

    return {
        "synthesis_response": FALLBACK_MESSAGE,
        "messages": [AIMessage(content=FALLBACK_MESSAGE)],
    }


nodes = [
    input_guardrail_node,
    intent_classifier_node,
    output_guardrail_node,
    fallback_node,
    retriever_node,
    web_search_node,
    query_rewriter_node,
    generator_node,
]

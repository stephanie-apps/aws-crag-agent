"""Node implementations used by the agent StateGraph."""

import asyncio

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from llm_guard import scan_output, scan_prompt

from app.core.config import settings
from app.features.agent.v1.guardrails import input_scanners, output_scanners
from app.features.agent.v1.llm import get_llm_client
from app.features.agent.v1.prompts.prompt_loader import get_prompt_content
from app.features.agent.v1.schemas import IntentSchema, OutputFeedback, TerraformOutput
from app.features.agent.v1.state import (
    GraphState,
)
from app.features.agent.v1.tools import retriever_tool, web_search_tool
from app.features.agent.v1.utils import (
    format_message_history,
    log_node_latency_and_token_use,
    log_node_status,
)


@log_node_latency_and_token_use
async def intent_classifier_node(state: GraphState):
    """Classify the user's intent as one of the UserIntent Enum values."""

    prompt_input = {"user_question": state.user_question}

    prompt_content = get_prompt_content(
        prompt_name="intent_classifier", variables=prompt_input
    )
    llm = get_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    structured_llm = llm.with_structured_output(IntentSchema)
    response = await structured_llm.ainvoke(messages)
    return {"intent": response.intent, "intent_reason": response.reason}


@log_node_latency_and_token_use
async def query_rewriter_node(state: GraphState):
    log_node_status("Optimizing query for RAG")

    prompt_input = {
        "user_question": state.user_question,
        "message_history": format_message_history(state.messages[-6:]),
    }

    prompt_content = get_prompt_content(
        prompt_name="query_rewriter", variables=prompt_input
    )
    llm = get_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    generator_chain = llm | StrOutputParser()
    response = await generator_chain.ainvoke(messages)
    return {"rewritten_user_question": response}


@log_node_latency_and_token_use
async def generator_node(state: GraphState):
    """Synthesizes tool outputs to generate the assistant's response."""
    log_node_status("Generating response")
    prompt_input = {
        "user_question": state.user_question,
        "generated_code": state.generated_code,
        "message_history": format_message_history(state.messages),
        "retrieval_results": state.retrieval_results,
        "web_search_results": state.web_search_results,
        "feedback": state.output_guardrail_feedback,
    }

    prompt_content = get_prompt_content(
        prompt_name="synthesis_generator", variables=prompt_input
    )
    llm = get_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    generator_chain = llm | StrOutputParser()
    response = await generator_chain.ainvoke(messages)
    return {"synthesis_response": response, "messages": [AIMessage(content=response)]}


@log_node_latency_and_token_use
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


@log_node_latency_and_token_use
async def web_search_node(state: GraphState):
    log_node_status("Performing Web Search")
    documents_with_sources, combined_web_context = await web_search_tool(
        state.rewritten_user_question or ""
    )
    return {
        "web_search_results": combined_web_context,
        "documents_with_sources": documents_with_sources,
    }


@log_node_latency_and_token_use
async def code_generator_node(state: GraphState) -> dict:
    log_node_status("Provisioning code")

    prompt_input = {
        "user_question": state.user_question,
        "generated_code": state.generated_code,
        "generated_code_err_feedback": state.generated_code_err_feedback,
        "retrieval_results": state.retrieval_results,
        "web_search_results": state.web_search_results,
    }

    prompt_content = get_prompt_content(
        prompt_name="code_generator", variables=prompt_input
    )
    llm = get_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    structured_llm = llm.with_structured_output(TerraformOutput)
    response = await structured_llm.ainvoke(messages)

    return {
        "generated_code": response.generated_code,
        "code_generation_retry_count": state.code_generation_retry_count + 1,
    }


async def run_cmd(cmd: list[str], cwd: str) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return process.returncode, stdout.decode(), stderr.decode()


@log_node_latency_and_token_use
async def code_validator_node(state: GraphState) -> dict:
    import shutil
    import tempfile
    from pathlib import Path

    log_node_status("Validating generated code")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        lockfile_src = Path("/opt/terraform/.terraform.lock.hcl")
        if lockfile_src.exists():
            shutil.copy(lockfile_src, tmp_path / ".terraform.lock.hcl")

        tf_file = tmp_path / "main.tf"
        test_file = tmp_path / "validate.tftest.hcl"

        test_hcl = (
            'mock_provider "aws" {}\n\nrun "validate_plan" {\n  command = plan\n}\n'
        )

        await asyncio.gather(
            asyncio.to_thread(
                tf_file.write_text, state.generated_code, encoding="utf-8"
            ),
            asyncio.to_thread(test_file.write_text, test_hcl, encoding="utf-8"),
        )

        rc, _, err = await run_cmd(
            ["terraform", "init", "-backend=false", "-no-color"], cwd=tmpdir
        )
        if rc != 0:
            return {"generated_code_err_feedback": f"Terraform Init Error:\n{err}"}

        # Check Syntax
        rc, _, err = await run_cmd(["terraform", "validate", "-no-color"], cwd=tmpdir)
        if rc != 0:
            return {"generated_code_err_feedback": f"Terraform Syntax Error:\n{err}"}

        # Checkov Security Scan & Terraform Plan
        sec_task = run_cmd(
            ["checkov", "-f", str(tf_file), "--quiet", "--compact"], cwd=tmpdir
        )
        plan_task = run_cmd(["terraform", "test", "-no-color"], cwd=tmpdir)

        (sec_rc, sec_out, _), (plan_rc, plan_out, plan_err) = await asyncio.gather(
            sec_task, plan_task
        )

        errors = []
        if sec_rc != 0:
            errors.append(f"Checkov Security Policy Failure:\n{sec_out}")
        if plan_rc != 0:
            details = plan_err.strip() or plan_out.strip()
            errors.append(f"Terraform Plan Execution Error:\n{details}")

        if errors:
            return {"generated_code_err_feedback": "\n\n".join(errors)}

    return {"generated_code_err_feedback": None}


@log_node_latency_and_token_use
async def input_guardrail_node(state: GraphState):
    """Input guardrail node that validates user input."""
    log_node_status("Verifying safety")

    sanitized_prompt, results_valid, _ = await asyncio.to_thread(
        scan_prompt, input_scanners, state.user_question, fail_fast=True
    )

    is_input_safe = all(results_valid.values())

    return {"is_input_safe": is_input_safe, "user_question": sanitized_prompt}


@log_node_latency_and_token_use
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


@log_node_latency_and_token_use
async def message_history_summarizer_node(state: GraphState):
    """Summarizes older conversation history into a system message.

    Always preserves the last 2 turns (last 4 messages). If the remaining
    older messages exceed message_history_summarization_token_threshold, summarizes all remaining messages.
    """
    message_history = state.messages
    number_of_kept_messages = settings.number_of_kept_messages
    messages_to_summarize = message_history[:-number_of_kept_messages]

    if len(message_history) <= number_of_kept_messages or (
        count_tokens_approximately(messages_to_summarize)
        <= settings.message_history_summarization_token_threshold
    ):
        return {}

    messages_to_keep = message_history[-number_of_kept_messages:]

    log_node_status("Summarizing message history")

    prompt_input = {
        "message_history": format_message_history(messages_to_summarize),
    }

    prompt_content = get_prompt_content(
        prompt_name="message_history_summarizer", variables=prompt_input
    )
    llm = get_llm_client(prompt_content.model_settings)
    messages = [
        SystemMessage(content=prompt_content.system_prompt),
        HumanMessage(content=prompt_content.user_prompt),
    ]
    message_history_summarizer_chain = llm | StrOutputParser()
    response = await message_history_summarizer_chain.ainvoke(messages)

    delete_all = [RemoveMessage(id=msg.id) for msg in message_history if msg.id]

    return {
        "messages": [*delete_all, SystemMessage(content=response), *messages_to_keep]
    }


@log_node_latency_and_token_use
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
    code_validator_node,
    code_generator_node,
    message_history_summarizer_node,
]

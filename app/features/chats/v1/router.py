import uuid

from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from app.core.exceptions import ResourceNotFoundException
from app.core.schemas import ApiResponse
from app.features.agent.v1.graph import (
    invoke_agent,
    stream_agent,
)
from app.features.chats.v1.schemas.req import (
    ChatRequest,
)
from app.features.chats.v1.schemas.res import (
    InitSessionResponse,
)

chat_router = APIRouter()


@chat_router.post("/session/new", response_model=InitSessionResponse)
async def get_new_session_id():
    new_id = str(uuid.uuid4())
    return ApiResponse(data={"session_id": new_id})


@chat_router.post("/session/invoke")
async def chat_invoke(request_obj: Request, request: ChatRequest):
    response = await invoke_agent(
        request.user_question,
        request.session_id,
        return_state=request.return_state,
        return_metadata=request.return_metadata,
        workflow=request_obj.app.state.workflow,
    )
    return ApiResponse(data={"response": response})


@chat_router.post("/session/stream")
async def chat_stream(request_obj: Request, request: ChatRequest):
    return EventSourceResponse(
        stream_agent(
            request.user_question,
            request.session_id,
            workflow=request_obj.app.state.workflow,
        )
    )


@chat_router.get("/{thread_id}/history")
async def get_thread_history(thread_id: uuid.UUID, request: Request):
    workflow = request.app.state.workflow
    snapshot = await workflow.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        raise ResourceNotFoundException()

    messages = snapshot.values.get("messages", [])
    conversation = [
        {
            "id": msg.id,
            "role": "user" if isinstance(msg, HumanMessage) else "assistant",
            "content": msg.content,
        }
        for msg in messages
        if isinstance(msg, (HumanMessage, AIMessage)) and msg.content
    ]

    return ApiResponse(
        data={
            "thread_id": thread_id,
            "messages": conversation,
        }
    )

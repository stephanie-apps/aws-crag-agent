import uuid

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_question: str
    session_id: uuid.UUID
    return_state: bool = False
    return_metadata: bool = False


class UpdateChatTitleRequest(BaseModel):
    title: str = Field(max_length=100)

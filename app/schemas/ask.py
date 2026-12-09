from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: str = "default"


class ChatResponse(BaseModel):
    answer: str

    source_ids: list[int] = Field(
        default_factory=list,
        description="ID использованных документов",
    )

    needs_human_support: bool = Field(
        default=False,
        description="Требуется ли помощь поддержки",
    )
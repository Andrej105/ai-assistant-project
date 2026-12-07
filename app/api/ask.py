from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_google_genai import ChatGoogleGenerativeAI

from main import answer
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.llm import get_llm


router = APIRouter()


@router.post("/ask", response_model=ChatResponse)
def ask(
    payload: ChatRequest,
    llm: Annotated[
        ChatGoogleGenerativeAI,
        Depends(get_llm),
    ],
) -> ChatResponse:
    result = answer(
        question=payload.question,
        llm=llm,
    )

    return ChatResponse(answer=result)
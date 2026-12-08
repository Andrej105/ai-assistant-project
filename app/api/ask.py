from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.chat import answer
from langchain_core.language_models import BaseChatModel

router = APIRouter()


@router.post("/ask", response_model=ChatResponse)
def ask(
    payload: ChatRequest,
    llm: Annotated[
        BaseChatModel,
        Depends(get_llm),
    ],
    db: Annotated[
        Session,
        Depends(get_db),
    ],
) -> ChatResponse:
    result = answer(
        db=db,
        question=payload.question,
        llm=llm,
    )

    return ChatResponse(answer=result)
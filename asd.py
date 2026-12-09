from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.schemas.ask import ChatRequest, ChatResponse


router = APIRouter()


BASE_DIR = Path(__file__).resolve().parents[2]
docs_path = BASE_DIR / "data" / "docs"


print("Путь к папке:", docs_path)

for path in docs_path.glob("*"):
    print(path)


@router.post("/agent", response_model=ChatResponse)
def ask_agent(
    payload: ChatRequest,
    llm: Annotated[
        BaseChatModel,
        Depends(get_llm),
    ],
) -> ChatResponse:
    agent = build_agent(llm)

    result = agent.invoke(
        {
            "messages": [
                ("human", payload.question),
            ],
        }
    )

    last_message = result["messages"][-1]

    return ChatResponse(
        answer=str(last_message.content),
    )
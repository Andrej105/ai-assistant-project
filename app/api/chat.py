from fastapi import APIRouter

from app.services.knowledge import get_context


router = APIRouter()


@router.get("/context")
def get_question_context(question: str):
    return get_context(question)
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session
from langchain_core.language_models import BaseChatModel

from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context
 
from langchain_core.prompts import ChatPromptTemplate


def answer(
    db: Session,
    question: str,
    llm: BaseChatModel,
):
    context = get_context(db, question)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Контекст: {context}\nВопрос: {question}",
            ),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )


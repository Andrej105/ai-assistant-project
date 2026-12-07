import os
from functools import cache

from langchain_google_genai import ChatGoogleGenerativeAI


CHAT_MODEL = os.getenv(
    "CHAT_MODEL",
    "gemini-3.5-flash-lite",
)


@cache
def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=os.environ["GEMINI_API_KEY"],
        timeout=20,
        max_retries=0,
    )
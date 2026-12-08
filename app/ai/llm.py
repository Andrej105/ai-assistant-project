import os
from functools import cache

from langchain.chat_models import BaseChatModel, init_chat_model


from app.config import settings

@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.chat_model,
        model_provider=settings.chat_model_provider,
        api_key=settings.chat_model_api_key,
        timeout=20,
        max_retries=0,
    )
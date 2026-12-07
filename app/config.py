from http.client import CannotSendHeader

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    gemini_api_key: str
    chat_model: str = "gemini-3.6-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    database_url: str

    model_config = SettingsConfigDict(
        env_file = BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore"
    )

settings = Settings():
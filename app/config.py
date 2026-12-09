from http.client import CannotSendHeader

from pydantic_settings import BaseSettings, SettingsConfigDict

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    database_url: str
    chat_model_api_key: str
    chat_model: str = "gemini-3.5-flash-lite"
    chat_model_provider: str = "google_genai"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    max_distance: float = 0.25

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

settings = Settings()
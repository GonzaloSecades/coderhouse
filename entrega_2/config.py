# Configuración centralizada (mismo patrón que la Entrega 1): las claves salen del ".env"
# y Pydantic avisa al iniciar si falta alguna.

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from schemas import LLMProvider


class Settings(BaseSettings):
    # Lee el ".env" que está junto a este archivo e ignora claves que no usamos.
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent / ".env", extra="ignore"
    )

    openai_api_key: SecretStr
    anthropic_api_key: SecretStr
    llm_provider: LLMProvider = "openai"


settings = Settings()  # pyright: ignore[reportCallIssue]

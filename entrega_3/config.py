# Configuración centralizada (mismo patrón que las Entregas 1 y 2): las claves salen del
# ".env" y Pydantic avisa al iniciar si falta alguna.

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from schemas import LLMProvider


class Settings(BaseSettings):
    # Lee el ".env" que está junto a este archivo e ignora claves que no usamos.
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent / ".env", extra="ignore"
    )

    # OpenAI es obligatoria: los embeddings (indexar y consultar) siempre usan OpenAI.
    openai_api_key: SecretStr
    # Anthropic solo hace falta si LLM_PROVIDER=anthropic (Anthropic no ofrece embeddings).
    anthropic_api_key: SecretStr | None = None
    llm_provider: LLMProvider = "openai"


settings = Settings()  # pyright: ignore[reportCallIssue]

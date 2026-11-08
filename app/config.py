from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="NER_", extra="ignore")

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_retries: int = 2  # re-asks when the reply is not valid JSON
    llm_timeout: float = 500.0  # seconds per request attempt (NER_LLM_TIMEOUT)
    llm_sdk_retries: int = 1  # retries on timeout/connection/429/5xx (NER_LLM_SDK_RETRIES)
    max_chunk_chars: int = 3000
    profiles_dir: str | None = None

    log_level: str = "INFO"  # DEBUG | INFO | WARNING | ERROR (NER_LOG_LEVEL)
    log_format: str = "text"  # text | json (NER_LOG_FORMAT)
    log_file: str | None = None  # also write to this file, rotating 10 MB x 5 (NER_LOG_FILE)
    log_text: bool = True  # include input text / raw LLM replies in DEBUG logs (NER_LOG_TEXT)


@lru_cache
def get_settings() -> Settings:
    return Settings()

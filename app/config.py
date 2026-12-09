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
    llm_max_tokens: int = 4096  # cap on reply tokens, 0 = no cap (NER_LLM_MAX_TOKENS)
    max_chunk_chars: int = 3000
    table_rows_per_chunk: int = 2  # table-like inputs (| or tab separated) are split into this many rows per call; 0 = off
    profiles_dir: str | None = None

    log_level: str = "INFO"  # DEBUG | INFO | WARNING | ERROR (NER_LOG_LEVEL)
    log_format: str = "text"  # text | json (NER_LOG_FORMAT)
    log_file: str | None = r"logs\ner-logs.log"  # also write to this file, rotating 10 MB x 5 (NER_LOG_FILE)
    log_text: bool = True  # include input text / raw LLM replies in DEBUG logs (NER_LOG_TEXT)


@lru_cache
def get_settings() -> Settings:
    return Settings()

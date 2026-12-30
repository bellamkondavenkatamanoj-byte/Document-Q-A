from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5433/rag"

    # Changing the embedding model means re-ingesting; embed_dim must match it.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache: str = ".models"

    # Claude is used when its key is set, otherwise Groq.
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    llm_retries: int = 2

    answer_model: str = "claude-opus-5-6"
    judge_model: str = "claude-opus-5-6"
    effort: str = "medium"

    chunk_chars: int = 1200
    chunk_overlap: int = 200
    candidates: int = 30  # taken from each retriever, and passed to the reranker
    top_k: int = 6  # passages sent to the LLM

    max_upload_mb: int = 50
    admin_token: str = ""  # when set, upload and delete need an X-Admin-Token header

    @property
    def groq_key(self) -> str:
        """The Groq key to use, or "" for Claude. A Groq key on the ANTHROPIC line is an easy slip."""
        if self.anthropic_api_key.startswith("gsk_"):
            return self.anthropic_api_key
        return "" if self.anthropic_api_key else self.groq_api_key


settings = Settings()

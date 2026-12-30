from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e2b-it-qat"
    ollama_num_predict: int = 512
    ollama_num_ctx: int = 4096

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "tiny_rag_chunks"

    chunk_size: int = 800
    chunk_overlap: int = 100

    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 16

    retrieval_top_k: int = 5
    retrieval_candidates: int = 20

    rag_max_context_chars: int = 5000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
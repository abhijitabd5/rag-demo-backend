# src/config/settings.py

import os
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Pinecone Configuration
    pinecone_api_key: str = Field(..., env="PINECONE_API_KEY")
    pinecone_environment: str = Field(default="us-east-1", env="PINECONE_ENV")
    pinecone_index: str = Field(default="rag-index-new", env="PINECONE_INDEX")
    pinecone_index_host: Optional[str] = Field(default=None, env="PINECONE_INDEX_HOST")

    # Model Configuration
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        env="EMBEDDING_MODEL"
    )
    generator_model: str = Field(
        default="microsoft/DialoGPT-medium",
        env="GENERATOR_MODEL"
    )

    # Hugging Face
    hf_api_token: Optional[str] = Field(default=None, env="HF_API_TOKEN")

    # Chunking Configuration
    chunk_size: int = Field(default=500, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, env="CHUNK_OVERLAP")

    # Retrieval Configuration
    top_k: int = Field(default=5, env="TOP_K")
    similarity_threshold: float = Field(default=0.7, env="SIMILARITY_THRESHOLD")

    # File Upload Configuration
    max_file_size: int = Field(default=50 * 1024 * 1024, env="MAX_FILE_SIZE")  # 50MB
    upload_dir: str = Field(default="data/uploads", env="UPLOAD_DIR")

    # Vector Configuration
    vector_dimension: int = Field(default=384, env="VECTOR_DIMENSION")  # for all-MiniLM-L6-v2

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "allow"


# Global settings instance
settings = Settings()

# Ensure upload directory exists
os.makedirs(settings.upload_dir, exist_ok=True)
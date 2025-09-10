# src/embeddings/embeddings.py

from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
import logging
from src.config.settings import settings

logger = logging.getLogger(__name__)


class Embeddings:
    """Handles text embedding generation using sentence-transformers."""

    def __init__(self, model_name: str = None):
        """
        Initialize the embedding model.

        Args:
            model_name: Name of the sentence-transformer model to use
        """
        self.model_name = model_name or settings.embedding_model
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            try:
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                logger.info("Embedding model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                raise
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            Numpy array representing the text embedding
        """
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Failed to embed text: {e}")
            raise

    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of numpy arrays representing text embeddings
        """
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return [embedding for embedding in embeddings]
        except Exception as e:
            logger.error(f"Failed to embed texts: {e}")
            raise

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query (alias for embed_text for clarity).

        Args:
            query: Query text to embed

        Returns:
            Numpy array representing the query embedding
        """
        return self.embed_text(query)

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.

        Returns:
            Embedding dimension
        """
        # Create a dummy embedding to get dimension
        dummy_embedding = self.embed_text("test")
        return len(dummy_embedding)

    def batch_embed(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings in batches for better memory management.

        Args:
            texts: List of texts to embed
            batch_size: Size of each batch

        Returns:
            List of numpy arrays representing text embeddings
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            try:
                batch_embeddings = self.model.encode(
                    batch_texts,
                    convert_to_numpy=True,
                    show_progress_bar=True if len(texts) > batch_size else False
                )
                all_embeddings.extend([embedding for embedding in batch_embeddings])
            except Exception as e:
                logger.error(f"Failed to embed batch {i // batch_size + 1}: {e}")
                raise

        return all_embeddings


# Global instance
embeddings = Embeddings()
# src/retriever/pinecone_client.py

from pinecone import Pinecone, PineconeApiException
from typing import List, Dict, Any, Optional, Tuple
import logging
import time
import numpy as np
from src.config.settings import settings

logger = logging.getLogger(__name__)


class PineconeClient:
    """Handles all Pinecone vector database operations."""

    def __init__(self):
        """Initialize Pinecone client."""
        self._pc = None
        self._index = None

    @property
    def pc(self) -> Pinecone:
        """Lazy load Pinecone client."""
        if self._pc is None:
            try:
                logger.info("Initializing Pinecone client")
                self._pc = Pinecone(api_key=settings.pinecone_api_key)
                logger.info("Pinecone client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Pinecone client: {e}")
                raise
        return self._pc

    @property
    def index(self):
        """Get or create the Pinecone index."""
        if self._index is None:
            try:
                # Check if index exists
                existing_indexes = [index.name for index in self.pc.list_indexes()]

                if settings.pinecone_index not in existing_indexes:
                    logger.info(f"Creating index: {settings.pinecone_index}")
                    self.pc.create_index(
                        name=settings.pinecone_index,
                        dimension=settings.vector_dimension,
                        metric="cosine",
                        spec={
                            "serverless": {
                                "cloud": "aws",
                                "region": settings.pinecone_environment
                            }
                        }
                    )
                    # Wait for index to be ready
                    while not self.pc.describe_index(settings.pinecone_index).status['ready']:
                        logger.info("Waiting for index to be ready...")
                        time.sleep(1)
                    logger.info(f"Index {settings.pinecone_index} created successfully")
                else:
                    logger.info(f"Using existing index: {settings.pinecone_index}")

                # Connect to the index
                if settings.pinecone_index_host:
                    self._index = self.pc.Index(settings.pinecone_index, host=settings.pinecone_index_host)
                else:
                    self._index = self.pc.Index(settings.pinecone_index)

                logger.info("Connected to index successfully")

            except PineconeApiException as e:
                logger.error(f"Pinecone API error: {e}")
                raise
            except Exception as e:
                logger.error(f"Failed to connect to index: {e}")
                raise

        return self._index

    def upsert_vectors(
            self,
            vectors: List[Tuple[str, List[float], Dict[str, Any]]],
            batch_size: int = 100
    ) -> Dict[str, Any]:
        """
        Upsert vectors to Pinecone index.

        Args:
            vectors: List of (id, vector, metadata) tuples
            batch_size: Number of vectors to upsert in each batch

        Returns:
            Dictionary containing upsert results
        """
        try:
            total_upserted = 0

            # Process in batches
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]

                # Format for Pinecone
                formatted_vectors = []
                for vector_id, vector, metadata in batch:
                    formatted_vectors.append({
                        'id': vector_id,
                        'values': vector if isinstance(vector, list) else vector.tolist(),
                        'metadata': metadata or {}
                    })

                # Upsert batch
                response = self.index.upsert(vectors=formatted_vectors)
                total_upserted += response.get('upserted_count', len(batch))

                logger.info(f"Upserted batch {i // batch_size + 1}: {len(batch)} vectors")

            logger.info(f"Total vectors upserted: {total_upserted}")
            return {'upserted_count': total_upserted}

        except Exception as e:
            logger.error(f"Failed to upsert vectors: {e}")
            raise

    def query_vectors(
            self,
            query_vector: np.ndarray,
            top_k: int = 5,
            filter_dict: Optional[Dict[str, Any]] = None,
            include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Query vectors from Pinecone index.

        Args:
            query_vector: Query vector
            top_k: Number of results to return
            filter_dict: Optional metadata filter
            include_metadata: Whether to include metadata in results

        Returns:
            List of matching vectors with scores and metadata
        """
        try:
            # Ensure query_vector is a list
            if isinstance(query_vector, np.ndarray):
                query_vector = query_vector.tolist()

            # Query the index
            response = self.index.query(
                vector=query_vector,
                top_k=top_k,
                filter=filter_dict,
                include_metadata=include_metadata,
                include_values=False  # We don't need the actual vectors back
            )

            # Format results
            results = []
            for match in response.get('matches', []):
                result = {
                    'id': match.get('id'),
                    'score': match.get('score', 0.0),
                    'metadata': match.get('metadata', {})
                }
                results.append(result)

            logger.info(f"Query returned {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"Failed to query vectors: {e}")
            raise

    def delete_vectors(self, vector_ids: List[str]) -> Dict[str, Any]:
        """
        Delete vectors from Pinecone index.

        Args:
            vector_ids: List of vector IDs to delete

        Returns:
            Dictionary containing deletion results
        """
        try:
            response = self.index.delete(ids=vector_ids)
            logger.info(f"Deleted {len(vector_ids)} vectors")
            return response
        except Exception as e:
            logger.error(f"Failed to delete vectors: {e}")
            raise

    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the index.

        Returns:
            Dictionary containing index statistics
        """
        try:
            stats = self.index.describe_index_stats()
            logger.info(f"Index stats: {stats}")
            return stats
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            raise

    def delete_all_vectors(self) -> Dict[str, Any]:
        """
        Delete all vectors from the index.

        Returns:
            Dictionary containing deletion results
        """
        try:
            response = self.index.delete(delete_all=True)
            logger.info("Deleted all vectors from index")
            return response
        except Exception as e:
            logger.error(f"Failed to delete all vectors: {e}")
            raise


# Global instance
pinecone_client = PineconeClient()
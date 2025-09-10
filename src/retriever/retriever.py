# src/retriever/retriever.py

from typing import List, Dict, Any, Optional
import logging
from src.embeddings.embeddings import Embeddings
from src.retriever.pinecone_client import PineconeClient
from src.config.settings import settings

logger = logging.getLogger(__name__)


class Retriever:
    """Handles document retrieval from vector database."""

    def __init__(
            self,
            embeddings: Optional[Embeddings] = None,
            pinecone_client: Optional[PineconeClient] = None,
            top_k: int = None,
            similarity_threshold: float = None
    ):
        """
        Initialize retriever.

        Args:
            embeddings: Embedding generation component
            pinecone_client: Vector database client
            top_k: Number of results to retrieve
            similarity_threshold: Minimum similarity score threshold
        """
        self.embeddings = embeddings or Embeddings()
        self.pinecone_client = pinecone_client or PineconeClient()
        self.top_k = top_k or settings.top_k
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold

    def retrieve(
            self,
            query: str,
            top_k: Optional[int] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents based on a query.

        Args:
            query: Search query
            top_k: Number of results to retrieve (overrides default)
            filter_metadata: Optional metadata filter
            similarity_threshold: Minimum similarity threshold (overrides default)

        Returns:
            List of retrieved documents with metadata
        """
        try:
            # Use provided values or defaults
            k = top_k or self.top_k
            threshold = similarity_threshold or self.similarity_threshold

            logger.info(f"Retrieving documents for query: '{query}' (top_k={k})")

            # Step 1: Generate query embedding
            query_embedding = self.embeddings.embed_query(query)

            # Step 2: Search in Pinecone
            search_results = self.pinecone_client.query_vectors(
                query_vector=query_embedding,
                top_k=k,
                filter_dict=filter_metadata,
                include_metadata=True
            )

            # Step 3: Filter by similarity threshold and format results
            filtered_results = []
            for result in search_results:
                score = result.get('score', 0.0)

                if score >= threshold:
                    formatted_result = {
                        'id': result.get('id'),
                        'score': score,
                        'text': result.get('metadata', {}).get('text', ''),
                        'metadata': result.get('metadata', {}),
                        # Extract commonly used metadata fields for convenience
                        'source': result.get('metadata', {}).get('filename', 'unknown'),
                        'chunk_index': result.get('metadata', {}).get('chunk_index', 0)
                    }
                    filtered_results.append(formatted_result)

            logger.info(f"Retrieved {len(filtered_results)} documents above threshold {threshold}")
            return filtered_results

        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
            raise

    def retrieve_by_document(
            self,
            query: str,
            document_name: str,
            top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks from a specific document.

        Args:
            query: Search query
            document_name: Name of the document to search in
            top_k: Number of results to retrieve

        Returns:
            List of retrieved document chunks
        """
        filter_metadata = {'filename': document_name}
        return self.retrieve(
            query=query,
            top_k=top_k,
            filter_metadata=filter_metadata
        )

    def retrieve_by_file_type(
            self,
            query: str,
            file_extension: str,
            top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks from documents of a specific type.

        Args:
            query: Search query
            file_extension: File extension to filter by (e.g., '.pdf', '.txt')
            top_k: Number of results to retrieve

        Returns:
            List of retrieved document chunks
        """
        filter_metadata = {'file_extension': file_extension}
        return self.retrieve(
            query=query,
            top_k=top_k,
            filter_metadata=filter_metadata
        )

    def retrieve_similar_chunks(
            self,
            reference_text: str,
            top_k: Optional[int] = None,
            exclude_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Find chunks similar to a reference text.

        Args:
            reference_text: Text to find similar chunks for
            top_k: Number of results to retrieve
            exclude_ids: List of vector IDs to exclude from results

        Returns:
            List of similar document chunks
        """
        try:
            results = self.retrieve(reference_text, top_k=top_k)

            # Filter out excluded IDs if provided
            if exclude_ids:
                results = [r for r in results if r['id'] not in exclude_ids]

            return results

        except Exception as e:
            logger.error(f"Failed to retrieve similar chunks: {e}")
            raise

    def get_context_window(
            self,
            query: str,
            max_tokens: int = 2000,
            top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Retrieve documents and format them into a context window.

        Args:
            query: Search query
            max_tokens: Maximum tokens for the context window
            top_k: Number of results to consider

        Returns:
            Dictionary containing formatted context and metadata
        """
        try:
            # Retrieve documents
            results = self.retrieve(query, top_k=top_k)

            if not results:
                return {
                    'context': '',
                    'sources': [],
                    'total_chunks': 0,
                    'truncated': False
                }

            # Build context string
            context_parts = []
            sources = []
            current_tokens = 0
            truncated = False

            for i, result in enumerate(results):
                chunk_text = result['text']
                # Rough token estimation (1 token ≈ 4 characters)
                chunk_tokens = len(chunk_text) // 4

                if current_tokens + chunk_tokens > max_tokens:
                    if i == 0:  # Include at least one chunk
                        context_parts.append(chunk_text[:max_tokens * 4])
                    truncated = True
                    break

                # Format chunk with source info
                source_info = f"[Source: {result['source']}, Chunk {result['chunk_index']}]"
                formatted_chunk = f"{source_info}\n{chunk_text}\n"

                context_parts.append(formatted_chunk)
                sources.append({
                    'source': result['source'],
                    'chunk_index': result['chunk_index'],
                    'score': result['score']
                })

                current_tokens += chunk_tokens

            context = "\n---\n".join(context_parts)

            return {
                'context': context,
                'sources': sources,
                'total_chunks': len(context_parts),
                'truncated': truncated,
                'estimated_tokens': current_tokens
            }

        except Exception as e:
            logger.error(f"Failed to get context window: {e}")
            raise

    def search_by_keywords(
            self,
            keywords: List[str],
            top_k: Optional[int] = None,
            combine_mode: str = 'OR'
    ) -> List[Dict[str, Any]]:
        """
        Search for documents containing specific keywords.

        Args:
            keywords: List of keywords to search for
            top_k: Number of results to retrieve
            combine_mode: How to combine keywords ('OR' or 'AND')

        Returns:
            List of matching document chunks
        """
        # Create query from keywords
        if combine_mode.upper() == 'AND':
            query = ' '.join(keywords)
        else:  # OR mode
            query = ' OR '.join(keywords)

        return self.retrieve(query, top_k=top_k)

    def get_retriever_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retriever.

        Returns:
            Dictionary containing retriever statistics
        """
        try:
            index_stats = self.pinecone_client.get_index_stats()

            return {
                'top_k': self.top_k,
                'similarity_threshold': self.similarity_threshold,
                'embedding_model': self.embeddings.model_name,
                'index_stats': index_stats
            }

        except Exception as e:
            logger.error(f"Error getting retriever stats: {e}")
            return {'error': str(e)}


# Global instance
retriever = Retriever()
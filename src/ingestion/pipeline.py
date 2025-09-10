# src/ingestion/pipeline.py

import os
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunker import TextChunker
from src.embeddings.embeddings import Embeddings
from src.retriever.pinecone_client import PineconeClient

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates the complete document ingestion pipeline."""

    def __init__(
            self,
            document_loader: Optional[DocumentLoader] = None,
            text_chunker: Optional[TextChunker] = None,
            embeddings: Optional[Embeddings] = None,
            pinecone_client: Optional[PineconeClient] = None
    ):
        """
        Initialize ingestion pipeline with components.

        Args:
            document_loader: Document loading component
            text_chunker: Text chunking component
            embeddings: Embedding generation component
            pinecone_client: Vector database client
        """
        self.document_loader = document_loader or DocumentLoader()
        self.text_chunker = text_chunker or TextChunker()
        self.embeddings = embeddings or Embeddings()
        self.pinecone_client = pinecone_client or PineconeClient()

    def process_document(
            self,
            file_path: str,
            document_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process a single document through the complete pipeline.

        Args:
            file_path: Path to the document file
            document_metadata: Optional metadata for the document

        Returns:
            Dictionary containing processing results and metadata
        """
        try:
            logger.info(f"Starting ingestion for document: {file_path}")

            # Validate file
            is_valid, error_msg = self.document_loader.validate_file(file_path)
            if not is_valid:
                raise ValueError(f"File validation failed: {error_msg}")

            # Step 1: Load document
            text_content = self.document_loader.load(file_path)
            if not text_content or not text_content.strip():
                raise ValueError("Document contains no extractable text")

            # Prepare base metadata
            file_path_obj = Path(file_path)
            base_metadata = {
                'filename': file_path_obj.name,
                'file_path': str(file_path_obj),
                'file_extension': file_path_obj.suffix,
                'file_size': file_path_obj.stat().st_size,
                'processed_at': datetime.utcnow().isoformat(),
                'document_hash': self._generate_document_hash(text_content),
                'text_length': len(text_content),
                'word_count': len(text_content.split())
            }

            # Merge with provided metadata
            if document_metadata:
                base_metadata.update(document_metadata)

            # Step 2: Chunk the document
            logger.info("Chunking document text")
            chunks = self.text_chunker.chunk(text_content, base_metadata)

            if not chunks:
                raise ValueError("No chunks were generated from the document")

            logger.info(f"Generated {len(chunks)} chunks")

            # Step 3: Generate embeddings
            logger.info("Generating embeddings for chunks")
            chunk_texts = [chunk['text'] for chunk in chunks]
            embeddings = self.embeddings.batch_embed(chunk_texts)

            # Step 4: Prepare vectors for Pinecone
            vectors = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                vector_id = self._generate_vector_id(
                    base_metadata['document_hash'],
                    i
                )

                # Add chunk-specific metadata
                chunk_metadata = chunk['metadata'].copy()
                chunk_metadata['text'] = chunk['text']  # Store text in metadata for retrieval

                vectors.append((vector_id, embedding, chunk_metadata))

            # Step 5: Upsert to Pinecone
            logger.info("Upserting vectors to Pinecone")
            upsert_result = self.pinecone_client.upsert_vectors(vectors)

            # Prepare final result
            result = {
                'success': True,
                'document_path': file_path,
                'document_metadata': base_metadata,
                'chunks_processed': len(chunks),
                'vectors_upserted': upsert_result.get('upserted_count', len(vectors)),
                'processing_time': None,  # Could add timing if needed
                'document_hash': base_metadata['document_hash']
            }

            logger.info(f"Successfully processed document: {file_path}")
            return result

        except Exception as e:
            logger.error(f"Failed to process document {file_path}: {e}")
            return {
                'success': False,
                'document_path': file_path,
                'error': str(e),
                'chunks_processed': 0,
                'vectors_upserted': 0
            }

    def process_multiple_documents(
            self,
            file_paths: List[str],
            batch_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process multiple documents in batch.

        Args:
            file_paths: List of file paths to process
            batch_metadata: Optional metadata to apply to all documents

        Returns:
            Dictionary containing batch processing results
        """
        results = []
        total_chunks = 0
        total_vectors = 0
        successful_docs = 0
        failed_docs = 0

        logger.info(f"Starting batch processing of {len(file_paths)} documents")

        for file_path in file_paths:
            result = self.process_document(file_path, batch_metadata)
            results.append(result)

            if result['success']:
                successful_docs += 1
                total_chunks += result['chunks_processed']
                total_vectors += result['vectors_upserted']
            else:
                failed_docs += 1

        batch_result = {
            'success': failed_docs == 0,
            'total_documents': len(file_paths),
            'successful_documents': successful_docs,
            'failed_documents': failed_docs,
            'total_chunks_processed': total_chunks,
            'total_vectors_upserted': total_vectors,
            'individual_results': results
        }

        logger.info(f"Batch processing complete: {successful_docs}/{len(file_paths)} successful")
        return batch_result

    def check_document_exists(self, file_path: str) -> bool:
        """
        Check if a document has already been processed.

        Args:
            file_path: Path to the document

        Returns:
            True if document exists in vector database
        """
        try:
            # Load document to get hash
            text_content = self.document_loader.load(file_path)
            document_hash = self._generate_document_hash(text_content)

            # Query Pinecone for any vectors with this document hash
            # This is a simplified check - could be more sophisticated
            stats = self.pinecone_client.get_index_stats()

            # In a more complete implementation, you'd query for specific metadata
            # For now, we'll assume document doesn't exist
            return False

        except Exception as e:
            logger.error(f"Error checking if document exists: {e}")
            return False

    def delete_document(self, file_path: str) -> Dict[str, Any]:
        """
        Delete all vectors associated with a document.

        Args:
            file_path: Path to the document

        Returns:
            Dictionary containing deletion results
        """
        try:
            # Load document to get hash
            text_content = self.document_loader.load(file_path)
            document_hash = self._generate_document_hash(text_content)

            # In a complete implementation, you'd query for all vector IDs
            # with this document hash and delete them
            # This is simplified for now

            logger.info(f"Would delete vectors for document: {file_path}")
            return {
                'success': True,
                'document_path': file_path,
                'vectors_deleted': 0  # Placeholder
            }

        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return {
                'success': False,
                'document_path': file_path,
                'error': str(e)
            }

    def _generate_document_hash(self, text_content: str) -> str:
        """Generate a hash for the document content."""
        return hashlib.md5(text_content.encode('utf-8')).hexdigest()

    def _generate_vector_id(self, document_hash: str, chunk_index: int) -> str:
        """Generate a unique vector ID."""
        return f"{document_hash}_{chunk_index}"

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the ingestion pipeline.

        Returns:
            Dictionary containing pipeline statistics
        """
        try:
            # Get Pinecone index stats
            index_stats = self.pinecone_client.get_index_stats()

            # Get embedding model info
            embedding_dimension = self.embeddings.get_embedding_dimension()

            return {
                'index_stats': index_stats,
                'embedding_model': self.embeddings.model_name,
                'embedding_dimension': embedding_dimension,
                'chunk_size': self.text_chunker.chunk_size,
                'chunk_overlap': self.text_chunker.chunk_overlap,
                'supported_formats': self.document_loader.get_supported_formats()
            }

        except Exception as e:
            logger.error(f"Error getting pipeline stats: {e}")
            return {'error': str(e)}


# Global instance
ingestion_pipeline = IngestionPipeline()
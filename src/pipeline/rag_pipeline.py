# src/pipeline/rag_pipeline.py

from typing import Dict, Any, List, Optional
import logging
import time
from datetime import datetime

from src.retriever.retriever import Retriever
from src.generator.generator import Generator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrates the complete Retrieval-Augmented Generation pipeline."""

    def __init__(
            self,
            retriever: Optional[Retriever] = None,
            generator: Optional[Generator] = None
    ):
        """
        Initialize RAG pipeline.

        Args:
            retriever: Document retrieval component
            generator: Text generation component
        """
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    def query(
            self,
            question: str,
            top_k: Optional[int] = None,
            similarity_threshold: Optional[float] = None,
            max_answer_length: Optional[int] = None,
            temperature: Optional[float] = None,
            include_sources: bool = True,
            filter_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process a query through the complete RAG pipeline.

        Args:
            question: User question
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity for retrieved docs
            max_answer_length: Maximum length of generated answer
            temperature: Sampling temperature for generation
            include_sources: Whether to include source information in response
            filter_metadata: Optional metadata filter for retrieval

        Returns:
            Dictionary containing answer, sources, and metadata
        """
        start_time = time.time()

        try:
            logger.info(f"Processing RAG query: '{question}'")

            # Step 1: Retrieve relevant documents
            logger.info("Starting document retrieval...")
            retrieval_start = time.time()

            retrieved_docs = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                filter_metadata=filter_metadata,
                similarity_threshold=similarity_threshold
            )

            retrieval_time = time.time() - retrieval_start
            logger.info(f"Retrieved {len(retrieved_docs)} documents in {retrieval_time:.2f}s")

            # Step 2: Generate answer using retrieved context
            logger.info("Starting answer generation...")
            generation_start = time.time()

            if retrieved_docs:
                answer = self.generator.generate_answer(
                    query=question,
                    context_chunks=retrieved_docs,
                    max_length=max_answer_length,
                    temperature=temperature
                )
            else:
                answer = "I couldn't find relevant information to answer your question. Please make sure relevant documents have been uploaded to the system."

            generation_time = time.time() - generation_start
            total_time = time.time() - start_time

            logger.info(f"Generated answer in {generation_time:.2f}s (total: {total_time:.2f}s)")

            # Step 3: Prepare response
            response = {
                'question': question,
                'answer': answer,
                'retrieved_documents_count': len(retrieved_docs),
                'processing_time': {
                    'retrieval_time': retrieval_time,
                    'generation_time': generation_time,
                    'total_time': total_time
                },
                'timestamp': datetime.utcnow().isoformat()
            }

            # Add source information if requested
            if include_sources and retrieved_docs:
                sources = []
                for doc in retrieved_docs:
                    source_info = {
                        'source': doc.get('source', 'unknown'),
                        'chunk_index': doc.get('chunk_index', 0),
                        'similarity_score': doc.get('score', 0.0),
                        'text_preview': doc.get('text', '')[:200] + "..." if len(
                            doc.get('text', '')) > 200 else doc.get('text', '')
                    }
                    sources.append(source_info)

                response['sources'] = sources

            # Add configuration info
            response['config'] = {
                'top_k_used': top_k or self.retriever.top_k,
                'similarity_threshold_used': similarity_threshold or self.retriever.similarity_threshold,
                'generator_model': self.generator.model_name,
                'retriever_model': self.retriever.embeddings.model_name
            }

            return response

        except Exception as e:
            error_time = time.time() - start_time
            logger.error(f"RAG pipeline failed after {error_time:.2f}s: {e}")

            return {
                'question': question,
                'answer': f"I encountered an error while processing your question: {str(e)}",
                'error': str(e),
                'retrieved_documents_count': 0,
                'processing_time': {
                    'total_time': error_time,
                    'error': True
                },
                'timestamp': datetime.utcnow().isoformat()
            }

    def batch_query(
            self,
            questions: List[str],
            **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.

        Args:
            questions: List of questions to process
            **kwargs: Additional arguments passed to query method

        Returns:
            List of query results
        """
        results = []

        logger.info(f"Processing batch of {len(questions)} queries")
        batch_start = time.time()

        for i, question in enumerate(questions):
            logger.info(f"Processing query {i + 1}/{len(questions)}")
            result = self.query(question, **kwargs)
            results.append(result)

        batch_time = time.time() - batch_start
        logger.info(f"Batch processing completed in {batch_time:.2f}s")

        return results

    def query_with_context_window(
            self,
            question: str,
            max_context_tokens: int = 2000,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Query with a specific context window size.

        Args:
            question: User question
            max_context_tokens: Maximum tokens for context window
            **kwargs: Additional arguments passed to query method

        Returns:
            Query result with context window information
        """
        try:
            # Get context window from retriever
            context_info = self.retriever.get_context_window(
                query=question,
                max_tokens=max_context_tokens,
                top_k=kwargs.get('top_k')
            )

            if not context_info['context']:
                return {
                    'question': question,
                    'answer': "No relevant context found for your question.",
                    'context_info': context_info,
                    'retrieved_documents_count': 0
                }

            # Generate answer with formatted context
            answer = self.generator.generate_answer(
                query=question,
                context_chunks=[{'text': context_info['context']}],
                max_length=kwargs.get('max_answer_length'),
                temperature=kwargs.get('temperature')
            )

            return {
                'question': question,
                'answer': answer,
                'context_info': context_info,
                'retrieved_documents_count': context_info['total_chunks'],
                'sources': context_info['sources']
            }

        except Exception as e:
            logger.error(f"Context window query failed: {e}")
            return {
                'question': question,
                'answer': f"Error processing query: {str(e)}",
                'error': str(e)
            }

    def get_similar_questions(
            self,
            question: str,
            top_k: int = 5
    ) -> List[str]:
        """
        Find similar questions from the knowledge base.

        Args:
            question: Input question
            top_k: Number of similar questions to return

        Returns:
            List of similar questions
        """
        try:
            # Retrieve similar content
            similar_docs = self.retriever.retrieve(
                query=question,
                top_k=top_k
            )

            # Extract questions or relevant text snippets
            similar_questions = []
            for doc in similar_docs:
                text = doc.get('text', '')
                # Simple heuristic to extract question-like sentences
                sentences = text.split('.')
                for sentence in sentences:
                    if '?' in sentence and len(sentence.strip()) > 10:
                        similar_questions.append(sentence.strip())
                        break
                else:
                    # If no questions found, use first sentence as context
                    if sentences and len(sentences[0].strip()) > 10:
                        similar_questions.append(sentences[0].strip() + "...")

            return similar_questions[:top_k]

        except Exception as e:
            logger.error(f"Failed to get similar questions: {e}")
            return []

    def explain_retrieval(
            self,
            question: str,
            top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Explain what documents were retrieved and why.

        Args:
            question: User question
            top_k: Number of documents to retrieve

        Returns:
            Detailed explanation of retrieval process
        """
        try:
            # Retrieve documents with full details
            retrieved_docs = self.retriever.retrieve(
                query=question,
                top_k=top_k or 10  # Get more for explanation
            )

            explanation = {
                'question': question,
                'total_retrieved': len(retrieved_docs),
                'retrieval_details': []
            }

            for i, doc in enumerate(retrieved_docs):
                detail = {
                    'rank': i + 1,
                    'source': doc.get('source', 'unknown'),
                    'similarity_score': doc.get('score', 0.0),
                    'chunk_index': doc.get('chunk_index', 0),
                    'text_length': len(doc.get('text', '')),
                    'text_preview': doc.get('text', '')[:300] + "..." if len(doc.get('text', '')) > 300 else doc.get(
                        'text', ''),
                    'metadata': {k: v for k, v in doc.get('metadata', {}).items() if k != 'text'}
                }
                explanation['retrieval_details'].append(detail)

            return explanation

        except Exception as e:
            logger.error(f"Failed to explain retrieval: {e}")
            return {
                'question': question,
                'error': str(e),
                'total_retrieved': 0,
                'retrieval_details': []
            }

    def health_check(self) -> Dict[str, Any]:
        """
        Check the health of all pipeline components.

        Returns:
            Health status of all components
        """
        try:
            # Test retriever
            retriever_stats = self.retriever.get_retriever_stats()
            retriever_healthy = 'error' not in retriever_stats

            # Test generator
            generator_health = self.generator.check_model_health()
            generator_healthy = generator_health.get('status') == 'healthy'

            # Test end-to-end with simple query
            test_query = "test query"
            test_result = self.query(test_query, top_k=1, include_sources=False)
            pipeline_healthy = 'error' not in test_result

            return {
                'overall_status': 'healthy' if (
                            retriever_healthy and generator_healthy and pipeline_healthy) else 'unhealthy',
                'components': {
                    'retriever': {
                        'status': 'healthy' if retriever_healthy else 'unhealthy',
                        'details': retriever_stats
                    },
                    'generator': {
                        'status': 'healthy' if generator_healthy else 'unhealthy',
                        'details': generator_health
                    },
                    'pipeline': {
                        'status': 'healthy' if pipeline_healthy else 'unhealthy',
                        'test_query_result': test_result
                    }
                },
                'timestamp': datetime.utcnow().isoformat()
            }

        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                'overall_status': 'unhealthy',
                'error': str(e),
                'timestamp': datetime.utcnow().isoformat()
            }


# Global instance
rag_pipeline = RAGPipeline()
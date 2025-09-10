# app/routes/query.py

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse
import logging

from src.pipeline.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["query"])

# Initialize RAG pipeline
rag_pipeline = RAGPipeline()


class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    question: str = Field(..., description="The question to ask", min_length=1)
    top_k: Optional[int] = Field(None, description="Number of documents to retrieve", ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, description="Minimum similarity threshold", ge=0.0, le=1.0)
    max_answer_length: Optional[int] = Field(None, description="Maximum length of generated answer", ge=10, le=2000)
    temperature: Optional[float] = Field(None, description="Sampling temperature", ge=0.0, le=2.0)
    include_sources: bool = Field(True, description="Whether to include source information")
    filter_metadata: Optional[Dict[str, Any]] = Field(None, description="Metadata filter for retrieval")


class BatchQueryRequest(BaseModel):
    """Request model for batch RAG queries."""
    questions: List[str] = Field(..., description="List of questions to ask", max_items=10)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    max_answer_length: Optional[int] = Field(None, ge=10, le=2000)
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    include_sources: bool = Field(True)


class ContextQueryRequest(BaseModel):
    """Request model for context window queries."""
    question: str = Field(..., min_length=1)
    max_context_tokens: int = Field(2000, description="Maximum tokens for context window", ge=100, le=8000)
    top_k: Optional[int] = Field(None, ge=1, le=20)


@router.post("/")
async def query_documents(request: QueryRequest):
    """
    Query documents using RAG pipeline.

    Args:
        request: Query request with question and optional parameters

    Returns:
        Generated answer with sources and metadata
    """
    try:
        logger.info(f"Processing query: {request.question}")

        # Execute RAG query
        result = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            max_answer_length=request.max_answer_length,
            temperature=request.temperature,
            include_sources=request.include_sources,
            filter_metadata=request.filter_metadata
        )

        return JSONResponse(
            status_code=200,
            content=result
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


@router.post("/batch")
async def batch_query_documents(request: BatchQueryRequest):
    """
    Process multiple queries in batch.

    Args:
        request: Batch query request with list of questions

    Returns:
        List of query results
    """
    try:
        logger.info(f"Processing batch query with {len(request.questions)} questions")

        if not request.questions:
            raise HTTPException(status_code=400, detail="No questions provided")

        # Execute batch query
        results = rag_pipeline.batch_query(
            questions=request.questions,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            max_answer_length=request.max_answer_length,
            temperature=request.temperature,
            include_sources=request.include_sources
        )

        return JSONResponse(
            status_code=200,
            content={
                "batch_results": results,
                "total_questions": len(request.questions),
                "success_count": len([r for r in results if 'error' not in r])
            }
        )

    except Exception as e:
        logger.error(f"Batch query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch query processing failed: {str(e)}")


@router.post("/context-window")
async def query_with_context_window(request: ContextQueryRequest):
    """
    Query with a specific context window size.

    Args:
        request: Context window query request

    Returns:
        Query result with context window information
    """
    try:
        logger.info(f"Processing context window query: {request.question}")

        result = rag_pipeline.query_with_context_window(
            question=request.question,
            max_context_tokens=request.max_context_tokens,
            top_k=request.top_k
        )

        return JSONResponse(
            status_code=200,
            content=result
        )

    except Exception as e:
        logger.error(f"Context window query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Context window query failed: {str(e)}")


@router.get("/similar")
async def get_similar_questions(
        question: str = Query(..., description="Question to find similar ones for"),
        top_k: int = Query(5, description="Number of similar questions to return", ge=1, le=10)
):
    """
    Find similar questions from the knowledge base.

    Args:
        question: Input question
        top_k: Number of similar questions to return

    Returns:
        List of similar questions
    """
    try:
        similar_questions = rag_pipeline.get_similar_questions(
            question=question,
            top_k=top_k
        )

        return JSONResponse(content={
            "question": question,
            "similar_questions": similar_questions
        })

    except Exception as e:
        logger.error(f"Similar questions query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Similar questions query failed: {str(e)}")


@router.post("/explain-retrieval")
async def explain_retrieval(
        question: str = Query(..., description="Question to explain retrieval for"),
        top_k: int = Query(10, description="Number of documents to analyze", ge=1, le=20)
):
    """
    Explain what documents were retrieved and why.

    Args:
        question: Question to analyze
        top_k: Number of documents to retrieve and analyze

    Returns:
        Detailed explanation of retrieval process
    """
    try:
        explanation = rag_pipeline.explain_retrieval(
            question=question,
            top_k=top_k
        )

        return JSONResponse(content=explanation)

    except Exception as e:
        logger.error(f"Retrieval explanation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval explanation failed: {str(e)}")


@router.get("/search-by-document")
async def search_by_document(
        question: str = Query(..., description="Question to search for"),
        document_name: str = Query(..., description="Name of the document to search in"),
        top_k: int = Query(5, description="Number of results to return", ge=1, le=10)
):
    """
    Search within a specific document.

    Args:
        question: Search question
        document_name: Name of the document
        top_k: Number of results to return

    Returns:
        Search results from the specified document
    """
    try:
        results = rag_pipeline.retriever.retrieve_by_document(
            query=question,
            document_name=document_name,
            top_k=top_k
        )

        return JSONResponse(content={
            "question": question,
            "document_name": document_name,
            "results": results,
            "total_found": len(results)
        })

    except Exception as e:
        logger.error(f"Document search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Document search failed: {str(e)}")


@router.get("/search-by-type")
async def search_by_file_type(
    question: str = Query(..., description="Question to search for"),
    file_extension: str = Query(..., description="File extension to filter by (e.g., '.pdf', '.txt')"),
    top_k: int = Query(5, description="Number of results to return", ge=1, le=10)
):
    """
    Search within documents filtered by file type.

    Args:
        question: Search question
        file_extension: File extension filter (e.g., '.pdf')
        top_k: Number of results to return

    Returns:
        Search results from documents matching the given file type
    """
    try:
        results = rag_pipeline.retriever.retrieve_by_file_type(
            query=question,
            file_extension=file_extension,
            top_k=top_k
        )

        return JSONResponse(content={
            "question": question,
            "file_extension": file_extension,
            "results": results,
            "total_found": len(results)
        })

    except Exception as e:
        logger.error(f"File type search failed: {e}")
        raise HTTPException(status_code=500, detail=f"File type search failed: {str(e)}")
# app/routes/documents.py

import os
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Query
from fastapi.responses import JSONResponse
import logging

from src.config.settings import settings
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.document_loader import DocumentLoader

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

# Initialize ingestion pipeline
ingestion_pipeline = IngestionPipeline()


@router.post("/upload")
async def upload_document(
        file: UploadFile = File(...),
        metadata: Optional[str] = Form(None)
):
    """
    Upload and process a document through the ingestion pipeline.

    Args:
        file: Document file to upload
        metadata: Optional JSON string with document metadata

    Returns:
        Processing results and metadata
    """
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")

        # Check file size
        if file.size and file.size > settings.max_file_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size: {settings.max_file_size / (1024 * 1024):.1f}MB"
            )

        # Check file format
        if not DocumentLoader.is_supported_format(file.filename):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format. Supported formats: {DocumentLoader.get_supported_formats()}"
            )

        # Create upload directory if it doesn't exist
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Save uploaded file
        file_path = upload_dir / file.filename

        # Handle duplicate filenames
        counter = 1
        original_path = file_path
        while file_path.exists():
            stem = original_path.stem
            suffix = original_path.suffix
            file_path = upload_dir / f"{stem}_{counter}{suffix}"
            counter += 1

        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"File saved to: {file_path}")

        # Parse metadata if provided
        doc_metadata = {}
        if metadata:
            try:
                import json
                doc_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                logger.warning(f"Invalid metadata JSON: {metadata}")

        # Add upload metadata
        doc_metadata.update({
            'uploaded_filename': file.filename,
            'content_type': file.content_type,
            'file_size': file.size
        })

        # Process document through ingestion pipeline
        result = ingestion_pipeline.process_document(
            file_path=str(file_path),
            document_metadata=doc_metadata
        )

        if result['success']:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Document uploaded and processed successfully",
                    "filename": file.filename,
                    "saved_as": file_path.name,
                    "processing_result": result
                }
            )
        else:
            # Clean up file if processing failed
            if file_path.exists():
                file_path.unlink()

            raise HTTPException(
                status_code=500,
                detail=f"Document processing failed: {result.get('error', 'Unknown error')}"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/upload-multiple")
async def upload_multiple_documents(
        files: List[UploadFile] = File(...),
        metadata: Optional[str] = Form(None)
):
    """
    Upload and process multiple documents.

    Args:
        files: List of document files to upload
        metadata: Optional JSON string with shared metadata

    Returns:
        Batch processing results
    """
    try:
        if len(files) > 10:  # Reasonable limit
            raise HTTPException(status_code=400, detail="Too many files. Maximum 10 files per batch.")

        # Parse shared metadata
        shared_metadata = {}
        if metadata:
            try:
                import json
                shared_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                logger.warning(f"Invalid metadata JSON: {metadata}")

        # Process each file
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)

        saved_files = []
        processing_results = []

        for file in files:
            try:
                # Validate and save file (similar to single upload)
                if not file.filename or not DocumentLoader.is_supported_format(file.filename):
                    continue

                if file.size and file.size > settings.max_file_size:
                    continue

                # Save file with unique name
                file_path = upload_dir / file.filename
                counter = 1
                original_path = file_path
                while file_path.exists():
                    stem = original_path.stem
                    suffix = original_path.suffix
                    file_path = upload_dir / f"{stem}_{counter}{suffix}"
                    counter += 1

                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

                saved_files.append(str(file_path))

            except Exception as e:
                logger.error(f"Failed to save file {file.filename}: {e}")
                continue

        # Process all saved files
        if saved_files:
            batch_result = ingestion_pipeline.process_multiple_documents(
                file_paths=saved_files,
                batch_metadata=shared_metadata
            )

            return JSONResponse(
                status_code=200,
                content={
                    "message": f"Processed {len(saved_files)} documents",
                    "batch_result": batch_result
                }
            )
        else:
            raise HTTPException(status_code=400, detail="No valid files to process")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch upload failed: {str(e)}")


@router.get("/list")
async def list_documents():
    """
    List all uploaded documents.

    Returns:
        List of uploaded documents with metadata
    """
    try:
        upload_dir = Path(settings.upload_dir)

        if not upload_dir.exists():
            return JSONResponse(content={"documents": []})

        documents = []
        for file_path in upload_dir.iterdir():
            if file_path.is_file() and DocumentLoader.is_supported_format(file_path.name):
                file_stats = file_path.stat()
                documents.append({
                    "filename": file_path.name,
                    "size": file_stats.st_size,
                    "created_at": file_stats.st_ctime,
                    "modified_at": file_stats.st_mtime,
                    "extension": file_path.suffix
                })

        return JSONResponse(content={
            "documents": documents,
            "total_count": len(documents)
        })

    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")


@router.delete("/delete/{filename}")
async def delete_document(filename: str):
    """
    Delete an uploaded document and its vectors.

    Args:
        filename: Name of the file to delete

    Returns:
        Deletion results
    """
    try:
        upload_dir = Path(settings.upload_dir)
        file_path = upload_dir / filename

        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Document not found")

        # Delete from vector database (if implemented)
        deletion_result = ingestion_pipeline.delete_document(str(file_path))

        # Delete physical file
        file_path.unlink()

        return JSONResponse(content={
            "message": f"Document {filename} deleted successfully",
            "deletion_result": deletion_result
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@router.get("/stats")
async def get_document_stats():
    """
    Get statistics about uploaded documents and the ingestion pipeline.

    Returns:
        Document and pipeline statistics
    """
    try:
        # Get pipeline stats
        pipeline_stats = ingestion_pipeline.get_pipeline_stats()

        # Get upload directory stats
        upload_dir = Path(settings.upload_dir)
        document_count = 0
        total_size = 0

        if upload_dir.exists():
            for file_path in upload_dir.iterdir():
                if file_path.is_file() and DocumentLoader.is_supported_format(file_path.name):
                    document_count += 1
                    total_size += file_path.stat().st_size

        return JSONResponse(content={
            "document_stats": {
                "total_documents": document_count,
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "upload_directory": str(upload_dir)
            },
            "pipeline_stats": pipeline_stats
        })

    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@router.post("/reprocess/{filename}")
async def reprocess_document(filename: str):
    """
    Reprocess an existing document.

    Args:
        filename: Name of the file to reprocess

    Returns:
        Reprocessing results
    """
    try:
        upload_dir = Path(settings.upload_dir)
        file_path = upload_dir / filename

        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Document not found")

        # Reprocess the document
        result = ingestion_pipeline.process_document(str(file_path))

        return JSONResponse(content={
            "message": f"Document {filename} reprocessed successfully",
            "processing_result": result
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to reprocess document: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to reprocess document: {str(e)}")
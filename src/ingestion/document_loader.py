# src/ingestion/document_loader.py

import os
from pathlib import Path
from typing import Optional
import logging
from pdfminer.high_level import extract_text
from docx import Document

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading text from various document formats."""

    @staticmethod
    def load(file_path: str) -> str:
        """
        Load text content from a file.

        Args:
            file_path: Path to the document file

        Returns:
            Extracted text content

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is not supported
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_extension = file_path.suffix.lower()

        try:
            if file_extension == '.txt':
                return DocumentLoader._load_txt(file_path)
            elif file_extension == '.pdf':
                return DocumentLoader._load_pdf(file_path)
            elif file_extension in ['.doc', '.docx']:
                return DocumentLoader._load_docx(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")

        except Exception as e:
            logger.error(f"Failed to load document {file_path}: {e}")
            raise

    @staticmethod
    def _load_txt(file_path: Path) -> str:
        """Load text from a .txt file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            logger.info(f"Loaded text file: {file_path}")
            return content
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                content = file.read()
            logger.info(f"Loaded text file with latin-1 encoding: {file_path}")
            return content

    @staticmethod
    def _load_pdf(file_path: Path) -> str:
        """Load text from a .pdf file using pdfminer."""
        try:
            content = extract_text(str(file_path))
            logger.info(f"Loaded PDF file: {file_path}")
            return content
        except Exception as e:
            logger.error(f"Failed to extract text from PDF {file_path}: {e}")
            raise

    @staticmethod
    def _load_docx(file_path: Path) -> str:
        """Load text from a .docx file."""
        try:
            doc = Document(file_path)
            content = []

            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content.append(paragraph.text)

            full_text = '\n'.join(content)
            logger.info(f"Loaded DOCX file: {file_path}")
            return full_text
        except Exception as e:
            logger.error(f"Failed to extract text from DOCX {file_path}: {e}")
            raise

    @staticmethod
    def get_supported_formats() -> list:
        """Get list of supported file formats."""
        return ['.txt', '.pdf', '.doc', '.docx']

    @staticmethod
    def is_supported_format(file_path: str) -> bool:
        """Check if a file format is supported."""
        file_extension = Path(file_path).suffix.lower()
        return file_extension in DocumentLoader.get_supported_formats()

    @staticmethod
    def validate_file(file_path: str) -> tuple[bool, Optional[str]]:
        """
        Validate if a file can be loaded.

        Args:
            file_path: Path to the file

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            file_path_obj = Path(file_path)

            if not file_path_obj.exists():
                return False, f"File not found: {file_path}"

            if not DocumentLoader.is_supported_format(file_path):
                return False, f"Unsupported file format: {file_path_obj.suffix}"

            if file_path_obj.stat().st_size == 0:
                return False, "File is empty"

            return True, None

        except Exception as e:
            return False, f"File validation error: {e}"
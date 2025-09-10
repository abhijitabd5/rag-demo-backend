# src/ingestion/chunker.py

import re
from typing import List, Optional
import logging
from src.config.settings import settings

logger = logging.getLogger(__name__)


class TextChunker:
    """Handles text chunking with overlap for optimal embedding."""

    def __init__(
            self,
            chunk_size: int = None,
            chunk_overlap: int = None,
            separators: Optional[List[str]] = None
    ):
        """
        Initialize text chunker.

        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
            separators: List of separators to split on (in order of preference)
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or [
            "\n\n",  # Double newline (paragraphs)
            "\n",  # Single newline
            ". ",  # Sentence end
            "! ",  # Exclamation
            "? ",  # Question
            "; ",  # Semicolon
            ", ",  # Comma
            " "  # Space (word boundary)
        ]

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[dict]:
        """
        Split text into chunks with metadata.

        Args:
            text: Input text to chunk
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text or not text.strip():
            logger.warning("Empty or whitespace-only text provided for chunking")
            return []

        # Clean the text
        text = self._clean_text(text)

        # Split into chunks
        chunks = self._split_text_recursive(text)

        # Create chunk objects with metadata
        chunk_objects = []
        for i, chunk_text in enumerate(chunks):
            chunk_metadata = metadata.copy() if metadata else {}
            chunk_metadata.update({
                'chunk_index': i,
                'chunk_count': len(chunks),
                'char_count': len(chunk_text),
                'word_count': len(chunk_text.split())
            })

            chunk_objects.append({
                'text': chunk_text,
                'metadata': chunk_metadata
            })

        logger.info(f"Text chunked into {len(chunk_objects)} pieces")
        return chunk_objects

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove leading/trailing whitespace
        text = text.strip()

        # Normalize quotes
        text = re.sub(r'[""]', '"', text)
        text = re.sub(r'[""]', "'", text)

        return text

    def _split_text_recursive(self, text: str) -> List[str]:
        """
        Recursively split text using separators in order of preference.

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        # Base case: if text is smaller than chunk size, return as is
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # Try each separator in order
        for separator in self.separators:
            if separator in text:
                chunks = []
                parts = text.split(separator)
                current_chunk = ""

                for i, part in enumerate(parts):
                    # Check if adding this part would exceed chunk size
                    test_chunk = current_chunk + (separator if current_chunk else "") + part

                    if len(test_chunk) <= self.chunk_size:
                        current_chunk = test_chunk
                    else:
                        # Current chunk is full, save it and start new one
                        if current_chunk:
                            chunks.append(current_chunk)

                        # If this single part is still too big, split it recursively
                        if len(part) > self.chunk_size:
                            sub_chunks = self._split_text_recursive(part)
                            chunks.extend(sub_chunks)
                            current_chunk = ""
                        else:
                            current_chunk = part

                # Add the last chunk if it exists
                if current_chunk:
                    chunks.append(current_chunk)

                # Add overlap between chunks
                return self._add_overlap(chunks)

        # If no separators worked, split by character count
        return self._split_by_chars(text)

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """Add overlap between consecutive chunks."""
        if len(chunks) <= 1 or self.chunk_overlap <= 0:
            return chunks

        overlapped_chunks = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped_chunks.append(chunk)
            else:
                # Get overlap from previous chunk
                prev_chunk = chunks[i - 1]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk

                # Add overlap to current chunk
                overlapped_chunk = overlap_text + " " + chunk
                overlapped_chunks.append(overlapped_chunk)

        return overlapped_chunks

    def _split_by_chars(self, text: str) -> List[str]:
        """Split text by character count as last resort."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at word boundary
            if end < len(text):
                # Find the last space before the cut-off
                while end > start and text[end] != ' ':
                    end -= 1

                # If no space found, use original end
                if end == start:
                    end = start + self.chunk_size

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start position with overlap consideration
            start = end - self.chunk_overlap if end - self.chunk_overlap > start else end

        return chunks

    def estimate_chunks(self, text: str) -> int:
        """
        Estimate number of chunks without actually splitting.

        Args:
            text: Input text

        Returns:
            Estimated number of chunks
        """
        if not text:
            return 0

        # Simple estimation based on text length
        effective_chunk_size = self.chunk_size - self.chunk_overlap
        estimated_chunks = max(1, len(text) // effective_chunk_size)
        return estimated_chunks


# Global instance
text_chunker = TextChunker()
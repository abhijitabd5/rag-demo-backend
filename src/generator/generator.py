# src/generator/generator.py

from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Any, Optional
import logging
import torch
from src.config.settings import settings

logger = logging.getLogger(__name__)


class Generator:
    """Handles text generation using Hugging Face models."""

    def __init__(
            self,
            model_name: str = None,
            max_length: int = 512,
            temperature: float = 0.7,
            do_sample: bool = True
    ):
        """
        Initialize text generator.

        Args:
            model_name: Name of the Hugging Face model to use
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            do_sample: Whether to use sampling
        """
        self.model_name = model_name or settings.generator_model
        self.max_length = max_length
        self.temperature = temperature
        self.do_sample = do_sample
        self._pipeline = None
        self._tokenizer = None

        # Check if GPU is available
        self.device = 0 if torch.cuda.is_available() else -1
        logger.info(f"Generator will use device: {'GPU' if self.device == 0 else 'CPU'}")

    @property
    def pipeline(self):
        """Lazy load the generation pipeline."""
        if self._pipeline is None:
            try:
                logger.info(f"Loading generation model: {self.model_name}")

                # For better compatibility, let's use a more standard approach
                if "gpt" in self.model_name.lower() or "llama" in self.model_name.lower():
                    self._pipeline = pipeline(
                        "text-generation",
                        model=self.model_name,
                        device=self.device,
                        torch_dtype=torch.float16 if self.device == 0 else torch.float32,
                        trust_remote_code=True
                    )
                else:
                    # Fallback to a reliable model if the specified one fails
                    try:
                        self._pipeline = pipeline(
                            "text-generation",
                            model=self.model_name,
                            device=self.device
                        )
                    except Exception as e:
                        logger.warning(f"Failed to load {self.model_name}, falling back to GPT-2")
                        self._pipeline = pipeline(
                            "text-generation",
                            model="gpt2",
                            device=self.device
                        )

                logger.info("Generation model loaded successfully")

            except Exception as e:
                logger.error(f"Failed to load generation model: {e}")
                raise

        return self._pipeline

    @property
    def tokenizer(self):
        """Lazy load the tokenizer."""
        if self._tokenizer is None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name if self._pipeline is None else self.pipeline.model.name_or_path
                )
                # Set pad token if not exists
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
            except Exception as e:
                logger.error(f"Failed to load tokenizer: {e}")
                raise
        return self._tokenizer

    def generate_answer(
            self,
            query: str,
            context_chunks: List[Dict[str, Any]],
            max_length: Optional[int] = None,
            temperature: Optional[float] = None
    ) -> str:
        """
        Generate an answer based on query and context.

        Args:
            query: User question
            context_chunks: Retrieved context chunks
            max_length: Maximum length of generated answer
            temperature: Sampling temperature

        Returns:
            Generated answer string
        """
        try:
            # Build prompt from context and query
            prompt = self._build_prompt(query, context_chunks)

            # Use provided parameters or defaults
            gen_length = max_length or self.max_length
            gen_temp = temperature or self.temperature

            logger.info(f"Generating answer for query: '{query}'")

            # Generate response
            response = self.pipeline(
                prompt,
                max_length=len(prompt.split()) + gen_length,  # Add to prompt length
                temperature=gen_temp,
                do_sample=self.do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
                truncation=True
            )

            # Extract generated text (remove the prompt part)
            generated_text = response[0]['generated_text']
            answer = generated_text[len(prompt):].strip()

            logger.info("Answer generated successfully")
            return answer

        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            # Return a fallback response
            return self._generate_fallback_answer(query, context_chunks)

    def _build_prompt(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Build a prompt from query and context chunks.

        Args:
            query: User question
            context_chunks: Retrieved context chunks

        Returns:
            Formatted prompt string
        """
        # Build context section
        context_parts = []
        for i, chunk in enumerate(context_chunks):
            chunk_text = chunk.get('text', '')
            source = chunk.get('source', 'unknown')

            context_parts.append(f"Context {i + 1} (from {source}):\n{chunk_text}")

        context_section = "\n\n".join(context_parts)

        # Build complete prompt
        if context_parts:
            prompt = f"""Based on the following context, please answer the question.

Context:
{context_section}

Question: {query}

Answer:"""
        else:
            # If no context, just ask the question
            prompt = f"""Question: {query}

Answer:"""

        return prompt

    def _generate_fallback_answer(
            self,
            query: str,
            context_chunks: List[Dict[str, Any]]
    ) -> str:
        """
        Generate a simple fallback answer when the model fails.

        Args:
            query: User question
            context_chunks: Retrieved context chunks

        Returns:
            Fallback answer string
        """
        if context_chunks:
            # Extract key information from context
            sources = list(set([chunk.get('source', 'unknown') for chunk in context_chunks]))

            return f"""I found relevant information from {len(context_chunks)} sources ({', '.join(sources[:3])}{'...' if len(sources) > 3 else ''}) 
related to your question: "{query}". However, I'm unable to generate a complete answer at the moment. 

Please review the retrieved context or try rephrasing your question."""
        else:
            return f"""I couldn't find relevant information to answer your question: "{query}". 
Please try rephrasing your question or check if the relevant documents have been uploaded to the system."""

    def generate_summary(
            self,
            text: str,
            max_length: Optional[int] = None
    ) -> str:
        """
        Generate a summary of the given text.

        Args:
            text: Text to summarize
            max_length: Maximum length of summary

        Returns:
            Generated summary
        """
        try:
            prompt = f"""Please provide a concise summary of the following text:

Text: {text}

Summary:"""

            gen_length = max_length or (self.max_length // 2)  # Summaries are typically shorter

            response = self.pipeline(
                prompt,
                max_length=len(prompt.split()) + gen_length,
                temperature=0.3,  # Lower temperature for more focused summaries
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
                truncation=True
            )

            generated_text = response[0]['generated_text']
            summary = generated_text[len(prompt):].strip()

            return summary

        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return f"Unable to generate summary. Original text length: {len(text)} characters."

    def check_model_health(self) -> Dict[str, Any]:
        """
        Check if the model is working properly.

        Returns:
            Dictionary containing health check results
        """
        try:
            # Try a simple generation
            test_prompt = "Hello, this is a test."
            response = self.pipeline(
                test_prompt,
                max_length=len(test_prompt.split()) + 10,
                temperature=0.7,
                do_sample=False,
                num_return_sequences=1
            )

            return {
                'status': 'healthy',
                'model_name': self.model_name,
                'device': 'GPU' if self.device == 0 else 'CPU',
                'test_response': response[0]['generated_text']
            }

        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'model_name': self.model_name
            }

    def get_generation_config(self) -> Dict[str, Any]:
        """
        Get current generation configuration.

        Returns:
            Dictionary containing generation settings
        """
        return {
            'model_name': self.model_name,
            'max_length': self.max_length,
            'temperature': self.temperature,
            'do_sample': self.do_sample,
            'device': 'GPU' if self.device == 0 else 'CPU'
        }


# Global instance
generator = Generator()
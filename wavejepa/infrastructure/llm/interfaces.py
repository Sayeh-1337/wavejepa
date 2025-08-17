"""LLM provider interfaces."""

from typing import Protocol, Optional, Dict, Any, List


class LLMProvider(Protocol):
    """Protocol for LLM providers that generate structured responses."""

    def complete(
        self,
        system: str,
        user: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Generate structured completion from system and user prompts.
        
        Args:
            system: System prompt defining the task and context
            user: User prompt with specific request
            tools: Optional list of tool definitions for function calling
            schema: Optional JSON schema for structured output validation
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
            
        Returns:
            Structured response as dictionary matching the provided schema
            
        Raises:
            ValueError: If the response doesn't match the expected schema
            RuntimeError: If provider fails to generate valid response
        """
        ...

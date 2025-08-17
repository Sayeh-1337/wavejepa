"""OpenAI API provider for LLM integration."""

import json
import os
import time
import logging
from typing import Dict, Any, List, Optional

from wavejepa.infrastructure.llm.interfaces import LLMProvider


logger = logging.getLogger(__name__)


class OpenAIProvider:
    """OpenAI API provider for real LLM responses.
    
    Requires OPENAI_API_KEY environment variable.
    Handles API calls with retries and validation.
    """

    def __init__(self, model: str = "gpt-4o-mini", max_retries: int = 3) -> None:
        """Initialize OpenAI provider.
        
        Args:
            model: OpenAI model to use
            max_retries: Maximum number of retry attempts
            
        Raises:
            RuntimeError: If OpenAI API key not found or openai package unavailable
        """
        self.model = model
        self.max_retries = max_retries
        
        # Check for API key
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable not found. "
                "Set it to use OpenAI provider."
            )
        
        # Try to import openai
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise RuntimeError(
                "openai package not installed. "
                "Install with: pip install openai"
            )
        
        logger.info(f"OpenAI provider initialized with model: {model}")

    def complete(
        self,
        system: str,
        user: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Generate structured completion using OpenAI API.
        
        Args:
            system: System prompt defining the task
            user: User prompt with specific request
            tools: Optional tool definitions (unused in current implementation)
            schema: JSON schema for structured output validation
            temperature: Sampling temperature for creativity
            
        Returns:
            Structured response matching the provided schema
            
        Raises:
            RuntimeError: If API call fails after retries
            ValueError: If response doesn't match schema
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        
        # Add schema instructions to system prompt if provided
        if schema:
            schema_prompt = (
                f"\n\nRespond with valid JSON matching this schema:\n"
                f"{json.dumps(schema, indent=2)}\n"
                f"Return only the JSON response, no additional text."
            )
            messages[0]["content"] += schema_prompt
        
        # Attempt API call with retries
        for attempt in range(self.max_retries):
            try:
                response = self._make_api_call(messages, temperature)
                
                # Parse and validate response
                parsed_response = self._parse_response(response)
                
                if schema:
                    self._validate_response(parsed_response, schema)
                
                return parsed_response
                
            except Exception as e:
                logger.warning(f"OpenAI API attempt {attempt + 1} failed: {e}")
                
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"OpenAI API failed after {self.max_retries} attempts: {e}")
                
                # Exponential backoff
                time.sleep(2 ** attempt)
        
        raise RuntimeError("OpenAI API failed - should not reach here")

    def _make_api_call(self, messages: List[Dict[str, str]], temperature: float) -> str:
        """Make OpenAI API call.
        
        Args:
            messages: Chat messages
            temperature: Sampling temperature
            
        Returns:
            Response content as string
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=1000,
            timeout=30
        )
        
        if not response.choices:
            raise RuntimeError("OpenAI API returned no choices")
        
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("OpenAI API returned empty content")
        
        return content

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from OpenAI.
        
        Args:
            response_text: Raw response text
            
        Returns:
            Parsed JSON as dictionary
            
        Raises:
            ValueError: If response is not valid JSON
        """
        # Try to extract JSON from response (in case there's extra text)
        response_text = response_text.strip()
        
        # Look for JSON block
        if "```json" in response_text:
            start = response_text.find("```json") + 7
            end = response_text.find("```", start)
            if end != -1:
                response_text = response_text[start:end].strip()
        
        # Remove common prefixes/suffixes
        if response_text.startswith("```"):
            response_text = response_text[3:].strip()
        if response_text.endswith("```"):
            response_text = response_text[:-3].strip()
        
        try:
            return json.loads(response_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response: {e}\nResponse: {response_text}")

    def _validate_response(self, response: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """Validate response against JSON schema.
        
        Args:
            response: Parsed response
            schema: JSON schema
            
        Raises:
            ValueError: If response doesn't match schema
        """
        try:
            # Try to use jsonschema if available
            try:
                import jsonschema
                jsonschema.validate(response, schema)
                return
            except ImportError:
                pass
            
            # Fallback validation
            self._basic_validate(response, schema)
            
        except Exception as e:
            raise ValueError(f"Response validation failed: {e}")

    def _basic_validate(self, response: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """Basic validation without jsonschema library."""
        # Check required fields
        if "required" in schema:
            for field in schema["required"]:
                if field not in response:
                    raise ValueError(f"Missing required field: {field}")
        
        # Check field types and basic constraints
        if "properties" in schema:
            for field, constraints in schema["properties"].items():
                if field in response:
                    value = response[field]
                    self._validate_field_basic(field, value, constraints)

    def _validate_field_basic(self, field: str, value: Any, constraints: Dict[str, Any]) -> None:
        """Basic field validation."""
        if "type" in constraints:
            expected_type = constraints["type"]
            
            if expected_type == "string" and not isinstance(value, str):
                raise ValueError(f"Field {field} must be string")
            elif expected_type == "integer" and not isinstance(value, int):
                raise ValueError(f"Field {field} must be integer")
            elif expected_type == "number" and not isinstance(value, (int, float)):
                raise ValueError(f"Field {field} must be number")
            elif expected_type == "array" and not isinstance(value, list):
                raise ValueError(f"Field {field} must be array")
        
        # Check basic constraints
        if isinstance(value, (int, float)):
            if "minimum" in constraints and value < constraints["minimum"]:
                raise ValueError(f"Field {field} below minimum")
            if "maximum" in constraints and value > constraints["maximum"]:
                raise ValueError(f"Field {field} above maximum")
        
        if isinstance(value, str) and "maxLength" in constraints:
            if len(value) > constraints["maxLength"]:
                raise ValueError(f"Field {field} too long")
        
        if isinstance(value, list):
            if "minItems" in constraints and len(value) < constraints["minItems"]:
                raise ValueError(f"Field {field} too few items")
            if "maxItems" in constraints and len(value) > constraints["maxItems"]:
                raise ValueError(f"Field {field} too many items")

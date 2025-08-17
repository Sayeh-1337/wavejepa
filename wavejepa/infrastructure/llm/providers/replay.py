"""Replay provider for loading recorded LLM responses from disk."""

import json
import hashlib
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from wavejepa.infrastructure.llm.interfaces import LLMProvider


logger = logging.getLogger(__name__)


class ReplayProvider:
    """Replay provider for loading recorded LLM responses.
    
    Loads previously recorded JSON responses keyed by prompt type and payload hash.
    Useful for reproducing exact LLM interactions and testing integration scenarios.
    """

    def __init__(self, replay_dir: str = "llm_replays") -> None:
        """Initialize replay provider.
        
        Args:
            replay_dir: Directory containing recorded JSON files
            
        Raises:
            FileNotFoundError: If replay directory doesn't exist
        """
        self.replay_dir = Path(replay_dir)
        
        if not self.replay_dir.exists():
            raise FileNotFoundError(f"Replay directory not found: {replay_dir}")
        
        # Load all replay files
        self.replays: Dict[str, Dict[str, Any]] = {}
        self._load_replays()
        
        logger.info(f"Replay provider initialized with {len(self.replays)} recordings from {replay_dir}")

    def complete(
        self,
        system: str,
        user: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Load recorded response for the given prompt.
        
        Args:
            system: System prompt
            user: User prompt  
            tools: Ignored in replay mode
            schema: Used for validation if provided
            temperature: Ignored in replay mode
            
        Returns:
            Recorded response matching the prompt
            
        Raises:
            KeyError: If no recording found for this prompt combination
            ValueError: If response doesn't match schema
        """
        # Create lookup key from prompts
        prompt_key = self._create_prompt_key(system, user)
        
        # Look up recorded response
        if prompt_key not in self.replays:
            available_keys = list(self.replays.keys())[:5]  # Show first 5 for debugging
            raise KeyError(
                f"No replay found for prompt key: {prompt_key[:32]}...\n"
                f"Available keys (first 5): {[k[:32] + '...' for k in available_keys]}"
            )
        
        response = self.replays[prompt_key].copy()
        
        # Validate against schema if provided
        if schema:
            self._validate_response(response, schema)
        
        logger.debug(f"Loaded replay response for key: {prompt_key[:32]}...")
        
        return response

    def _load_replays(self) -> None:
        """Load all replay files from the replay directory."""
        for replay_file in self.replay_dir.glob("*.json"):
            try:
                with open(replay_file, "r", encoding="utf-8") as f:
                    replay_data = json.load(f)
                
                # Replay files should contain a mapping of prompt_key -> response
                if isinstance(replay_data, dict):
                    self.replays.update(replay_data)
                    logger.debug(f"Loaded {len(replay_data)} replays from {replay_file.name}")
                else:
                    logger.warning(f"Invalid replay file format: {replay_file.name}")
                    
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load replay file {replay_file.name}: {e}")

    def _create_prompt_key(self, system: str, user: str) -> str:
        """Create a deterministic key for prompt combination.
        
        Args:
            system: System prompt
            user: User prompt
            
        Returns:
            SHA-256 hash of combined prompts
        """
        # Combine prompts in a deterministic way
        combined = f"SYSTEM:{system}\nUSER:{user}"
        
        # Create hash
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def _validate_response(self, response: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """Validate response against JSON schema.
        
        Args:
            response: Recorded response
            schema: JSON schema for validation
            
        Raises:
            ValueError: If response doesn't match schema
        """
        try:
            # Basic validation - check required fields
            if "required" in schema:
                for field in schema["required"]:
                    if field not in response:
                        raise ValueError(f"Missing required field: {field}")
            
            # Check field types and constraints
            if "properties" in schema:
                for field, constraints in schema["properties"].items():
                    if field in response:
                        value = response[field]
                        self._validate_field(field, value, constraints)
                        
        except Exception as e:
            raise ValueError(f"Replay response validation failed: {e}") from e

    def _validate_field(self, field: str, value: Any, constraints: Dict[str, Any]) -> None:
        """Validate individual field against constraints."""
        if "type" in constraints:
            expected_type = constraints["type"]
            if expected_type == "string" and not isinstance(value, str):
                raise ValueError(f"Field {field} must be string, got {type(value)}")
            elif expected_type == "integer" and not isinstance(value, int):
                raise ValueError(f"Field {field} must be integer, got {type(value)}")
            elif expected_type == "number" and not isinstance(value, (int, float)):
                raise ValueError(f"Field {field} must be number, got {type(value)}")
            elif expected_type == "array" and not isinstance(value, list):
                raise ValueError(f"Field {field} must be array, got {type(value)}")

    def get_available_keys(self) -> List[str]:
        """Get list of available replay keys.
        
        Returns:
            List of prompt keys that have recorded responses
        """
        return list(self.replays.keys())

    def save_response(self, system: str, user: str, response: Dict[str, Any]) -> None:
        """Save a new response to the replay collection.
        
        Args:
            system: System prompt
            user: User prompt
            response: Response to save
        """
        prompt_key = self._create_prompt_key(system, user)
        self.replays[prompt_key] = response
        
        # Save updated replays to a new file
        output_file = self.replay_dir / "new_replays.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.replays, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved new replay response to {output_file}")

    def create_replay_template(self, output_file: str = "replay_template.json") -> None:
        """Create a template file showing the expected replay format.
        
        Args:
            output_file: Output file path for template
        """
        template = {
            "example_prompt_hash_1": {
                "primary": "Example goal",
                "subgoals": ["subgoal 1", "subgoal 2"],
                "horizon": 20
            },
            "example_prompt_hash_2": {
                "steps": [
                    {"t0": 0, "length": 5, "skill": "move", "actions_hint": [1, 2]}
                ],
                "notes": "Example plan"
            }
        }
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(template, f, indent=2)
        
        logger.info(f"Created replay template: {output_file}")

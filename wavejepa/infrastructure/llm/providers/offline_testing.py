"""Offline testing provider for deterministic LLM responses."""

import json
import random
from typing import Dict, Any, List, Optional

from wavejepa.infrastructure.llm.interfaces import LLMProvider


class OfflineTestingProvider:
    """Deterministic LLM provider for testing and CI environments.
    
    Provides predefined, schema-compliant responses without network calls.
    Uses seeded randomization for reproducible variety in responses.
    """

    def __init__(self, seed: int = 42) -> None:
        """Initialize offline testing provider.
        
        Args:
            seed: Random seed for reproducible outputs
        """
        self.seed = seed
        random.seed(seed)  # Set global seed
        self.rng = random.Random(seed)
        
        # Predefined response templates
        self._goal_templates = [
            {
                "primary": "Navigate safely to destination",
                "subgoals": ["Avoid obstacles", "Maintain balance", "Optimize path"],
                "horizon": 20
            },
            {
                "primary": "Complete exploration efficiently", 
                "subgoals": ["Map environment", "Collect items", "Return to start"],
                "horizon": 30
            },
            {
                "primary": "Defeat enemies strategically",
                "subgoals": ["Conserve ammo", "Use cover", "Target priority enemies"],
                "horizon": 25
            }
        ]
        
        self._plan_templates = [
            {
                "steps": [
                    {"t0": 0, "length": 5, "skill": "move_forward", "actions_hint": [2]},
                    {"t0": 5, "length": 3, "skill": "turn", "actions_hint": [4, 5]},
                    {"t0": 8, "length": 7, "skill": "attack", "actions_hint": [6]}
                ],
                "notes": "Conservative approach prioritizing safety"
            },
            {
                "steps": [
                    {"t0": 0, "length": 8, "skill": "explore", "actions_hint": [2, 4]},
                    {"t0": 8, "length": 4, "skill": "collect", "actions_hint": [6]},
                    {"t0": 12, "length": 6, "skill": "return", "actions_hint": [3, 5]}
                ],
                "notes": "Balanced exploration and exploitation"
            }
        ]
        
        self._pref_templates = [
            {"weight": 0.1, "rationale": "Increase exploration to find better solutions"},
            {"weight": -0.05, "rationale": "Reduce risk-taking after unsafe episodes"},
            {"weight": 0.0, "rationale": "Current preference balance seems appropriate"},
            {"weight": 0.15, "rationale": "Encourage more aggressive goal pursuit"},
            {"weight": -0.1, "rationale": "Too much emphasis on speed over safety"}
        ]
        
        self._critique_templates = [
            {
                "failure_modes": ["Excessive hesitation", "Suboptimal pathfinding"],
                "suggestions": ["Be more decisive", "Use A* planning", "Trust sensors more"]
            },
            {
                "failure_modes": ["Poor resource management", "Tunnel vision"],
                "suggestions": ["Monitor ammo levels", "Scan environment regularly", "Plan ahead"]
            },
            {
                "failure_modes": ["Reckless behavior", "Ignoring constraints"],
                "suggestions": ["Respect safety limits", "Check damage levels", "Use defensive positioning"]
            }
        ]

    def complete(
        self,
        system: str,
        user: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Generate deterministic structured response.
        
        Args:
            system: System prompt (used to determine response type)
            user: User prompt (influences response selection)
            tools: Ignored in offline mode
            schema: Used for response validation
            temperature: Affects response variety (higher = more random selection)
            
        Returns:
            Schema-compliant structured response
            
        Raises:
            ValueError: If no matching response template found
        """
        # Determine response type from system prompt
        response_type = self._detect_prompt_type(system)
        
        # Select template based on type and temperature
        template = self._select_template(response_type, temperature)
        
        # Add variety based on user prompt and temperature
        response = self._add_variety(template, user, temperature)
        
        # Validate against schema if provided
        if schema:
            self._validate_response(response, schema)
        
        return response

    def _detect_prompt_type(self, system: str) -> str:
        """Detect the type of prompt from system message."""
        system_lower = system.lower()
        
        if ("planner" in system_lower or "action sequence" in system_lower or "plan sketch" in system_lower or 
            "action plan" in system_lower or "create plan" in system_lower or "plan the next" in system_lower or
            system_lower.startswith("plan")):
            return "plan"
        elif "goal" in system_lower or "subgoal" in system_lower:
            return "goals"
        elif "preference" in system_lower or "weight" in system_lower or "advisor" in system_lower:
            return "preferences"
        elif "critique" in system_lower or "feedback" in system_lower or "coach" in system_lower:
            return "critique"
        else:
            # Default to goals if unclear
            return "goals"

    def _select_template(self, response_type: str, temperature: float) -> Dict[str, Any]:
        """Select response template based on type and temperature."""
        templates = {
            "goals": self._goal_templates,
            "plan": self._plan_templates,
            "preferences": self._pref_templates,
            "critique": self._critique_templates
        }
        
        template_list = templates.get(response_type, self._goal_templates)
        
        if temperature < 0.1:
            # Always use first template for deterministic mode
            return template_list[0].copy()
        else:
            # Random selection with temperature-based weighting
            return self.rng.choice(template_list).copy()

    def _add_variety(self, template: Dict[str, Any], user: str, temperature: float) -> Dict[str, Any]:
        """Add variety to template based on user prompt and temperature."""
        if temperature < 0.1:
            return template  # No variety in deterministic mode
        
        # Hash user prompt to create consistent variations
        user_hash = hash(user) % 1000
        
        # Apply hash-based modifications
        if "horizon" in template:
            # Adjust horizon slightly based on user prompt
            base_horizon = template["horizon"]
            template["horizon"] = max(5, base_horizon + (user_hash % 10) - 5)
        
        if "weight" in template:
            # Adjust preference weight slightly
            base_weight = template["weight"]
            adjustment = (user_hash % 20 - 10) / 100.0  # ±0.1 range
            template["weight"] = max(-0.5, min(0.5, base_weight + adjustment))
        
        return template

    def _validate_response(self, response: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """Validate response against JSON schema.
        
        Args:
            response: Generated response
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
            raise ValueError(f"Response validation failed: {e}") from e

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
        
        # Check numeric constraints
        if isinstance(value, (int, float)):
            if "minimum" in constraints and value < constraints["minimum"]:
                raise ValueError(f"Field {field} below minimum: {value} < {constraints['minimum']}")
            if "maximum" in constraints and value > constraints["maximum"]:
                raise ValueError(f"Field {field} above maximum: {value} > {constraints['maximum']}")
        
        # Check string length
        if isinstance(value, str):
            if "maxLength" in constraints and len(value) > constraints["maxLength"]:
                raise ValueError(f"Field {field} too long: {len(value)} > {constraints['maxLength']}")
        
        # Check array constraints
        if isinstance(value, list):
            if "minItems" in constraints and len(value) < constraints["minItems"]:
                raise ValueError(f"Field {field} too few items: {len(value)} < {constraints['minItems']}")
            if "maxItems" in constraints and len(value) > constraints["maxItems"]:
                raise ValueError(f"Field {field} too many items: {len(value)} > {constraints['maxItems']}")

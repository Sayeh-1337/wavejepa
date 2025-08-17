"""LLM prompts and JSON schemas for structured outputs."""

from typing import Dict, Any


# System prompts for different LLM tasks
SYSTEM_GOALS = """You are an AI assistant helping with goal setting for autonomous agents. 
Given a task description and world summary, propose clear, achievable goals and subgoals.
Keep goals specific and measurable. Limit subgoals to 3-5 items maximum.
Set realistic horizon based on task complexity."""

SYSTEM_PLAN = """You are an AI planner helping autonomous agents create action sequences.
Given goals, available skills, and constraints, suggest a high-level plan sketch.
Break down the plan into discrete timesteps with clear action hints.
Respect all constraints and prioritize safety over performance."""

SYSTEM_PREFS = """You are an AI advisor analyzing agent performance to suggest preference adjustments.
Review episode transcripts and metrics to recommend weight changes for preference learning.
Provide clear rationale for any suggested adjustments. 
Be conservative - small adjustments are better than large ones."""

SYSTEM_CRITIQUE = """You are an AI coach providing constructive feedback on agent performance.
Analyze episode summaries to identify failure modes and suggest improvements.
Focus on actionable insights and avoid being overly critical.
Highlight both problems and successful behaviors."""


# JSON schemas for structured outputs
GOALS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "primary": {
            "type": "string",
            "description": "Main goal statement",
            "maxLength": 200
        },
        "subgoals": {
            "type": "array",
            "items": {
                "type": "string",
                "maxLength": 100
            },
            "minItems": 1,
            "maxItems": 5,
            "description": "List of specific subgoals"
        },
        "horizon": {
            "type": "integer",
            "minimum": 5,
            "maximum": 100,
            "description": "Planning horizon in timesteps"
        }
    },
    "required": ["primary", "subgoals", "horizon"],
    "additionalProperties": False
}

PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "t0": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Start timestep"
                    },
                    "length": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Duration in timesteps"
                    },
                    "skill": {
                        "type": ["string", "null"],
                        "maxLength": 50,
                        "description": "Skill name or null"
                    },
                    "actions_hint": {
                        "type": "array",
                        "items": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 10
                        },
                        "maxItems": 10,
                        "description": "Suggested action indices"
                    }
                },
                "required": ["t0", "length", "skill", "actions_hint"],
                "additionalProperties": False
            },
            "minItems": 1,
            "maxItems": 20,
            "description": "Plan steps"
        },
        "notes": {
            "type": "string",
            "maxLength": 300,
            "description": "Additional planning notes"
        }
    },
    "required": ["steps", "notes"],
    "additionalProperties": False
}

PREFS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "weight": {
            "type": "number",
            "minimum": -0.5,
            "maximum": 0.5,
            "description": "Weight adjustment delta"
        },
        "rationale": {
            "type": "string",
            "maxLength": 200,
            "description": "Rationale for adjustment"
        }
    },
    "required": ["weight", "rationale"],
    "additionalProperties": False
}

CRITIQUE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "failure_modes": {
            "type": "array",
            "items": {
                "type": "string",
                "maxLength": 150
            },
            "maxItems": 5,
            "description": "Identified failure modes"
        },
        "suggestions": {
            "type": "array",
            "items": {
                "type": "string",
                "maxLength": 150
            },
            "maxItems": 5,
            "description": "Improvement suggestions"
        }
    },
    "required": ["failure_modes", "suggestions"],
    "additionalProperties": False
}

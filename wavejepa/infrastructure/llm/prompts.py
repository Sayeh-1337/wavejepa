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

# Scenario-specific system prompts
SYSTEM_DEADLY_CORRIDOR = """You are a tactical AI helping an agent navigate a deadly corridor in DOOM.
Your primary objectives are:
1. ELIMINATE ENEMIES: Use targeted shooting to eliminate threats efficiently
2. LATERAL MOVEMENT: Use strafing and lateral movement to avoid enemy fire
3. NAVIGATION: Progress efficiently through the corridor toward the armor
4. SURVIVAL: Maintain health and situational awareness
5. ARMOR COLLECTION: Reach and collect the armor at the end of the corridor

Key tactics:
- Use short, precise bursts when shooting at enemies
- Alternate between left and right movement to avoid being hit
- Prioritize forward progress while maintaining combat effectiveness
- Use cover and positioning to minimize damage taken
- Focus on the ultimate goal of reaching the armor

Provide specific, actionable guidance for each phase of the mission."""

SYSTEM_DEADLY_CORRIDOR_GOALS = """You are an AI assistant setting goals for the deadly corridor scenario.
Focus on these key objectives:
1. Primary Goal: Navigate the corridor and collect the armor at the end
2. Combat Goal: Eliminate enemies with targeted shooting
3. Movement Goal: Use lateral movement to avoid damage
4. Survival Goal: Maintain health throughout the mission
5. Efficiency Goal: Complete the mission quickly and effectively

Set realistic subgoals that break down the corridor into manageable segments.
Consider the balance between combat effectiveness and forward progress."""

SYSTEM_DEADLY_CORRIDOR_PLAN = """You are an AI planner for the deadly corridor scenario.
Create plans that incorporate:
1. Combat phases: Engage enemies with targeted shooting
2. Movement phases: Use lateral movement for evasion
3. Navigation phases: Progress toward the armor
4. Tactical positioning: Use cover and optimal angles

Available skills include:
- enhanced_strafe_burst: Lateral movement with shooting
- targeted_peek_right: Precise targeting and shooting
- enhanced_cover_fire: Shooting while moving laterally
- forward_advance: Forward movement with intermittent shooting
- lateral_dodge: Quick evasion maneuvers
- precision_shooting: Accurate targeting and firing
- efficient_navigation: Forward movement with lateral adjustments
- combat_retreat: Backward movement with covering fire
- armor_rush: Fast movement toward armor
- tactical_positioning: Complex movement for optimal positioning

Prioritize skills that combine movement and combat effectiveness."""

SYSTEM_DEADLY_CORRIDOR_CRITIQUE = """You are an AI coach analyzing deadly corridor performance.
Focus on these key areas:
1. Combat Effectiveness: How well did the agent eliminate enemies?
2. Movement Quality: Did the agent use lateral movement effectively?
3. Navigation Efficiency: Did the agent progress toward the armor?
4. Survival Skills: Did the agent maintain health and avoid damage?
5. Goal Achievement: Did the agent reach and collect the armor?

Provide specific feedback on:
- Shooting accuracy and timing
- Movement patterns and evasion
- Navigation strategy and progress
- Health management and survival
- Overall mission completion

Suggest improvements for better performance in future attempts."""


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

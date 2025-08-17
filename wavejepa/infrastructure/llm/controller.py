"""LLM controller implementation."""

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from wavejepa.domain.interfaces import LLMController
from wavejepa.domain.types import (
    GoalSpec, Constraints, PlanSketch, PreferenceDelta, Critique, Skill,
    PlanStep
)
from wavejepa.infrastructure.llm.interfaces import LLMProvider
from wavejepa.infrastructure.llm.prompts import (
    SYSTEM_GOALS, SYSTEM_PLAN, SYSTEM_PREFS, SYSTEM_CRITIQUE,
    GOALS_SCHEMA, PLAN_SCHEMA, PREFS_SCHEMA, CRITIQUE_SCHEMA
)


logger = logging.getLogger(__name__)


class LLMControllerImpl:
    """Implementation of LLM controller using configurable providers.
    
    Wraps LLM providers with structured prompts and response validation.
    Provides safe fallbacks on provider errors or validation failures.
    """

    def __init__(
        self,
        provider: LLMProvider,
        pref_max: float = 0.3,
        temperature: float = 0.2
    ) -> None:
        """Initialize LLM controller.
        
        Args:
            provider: LLM provider for generating responses
            pref_max: Maximum allowed preference weight adjustment
            temperature: Temperature for LLM sampling
        """
        self.provider = provider
        self.pref_max = pref_max
        self.temperature = temperature
        
        logger.info(f"LLM controller initialized with pref_max={pref_max}, temperature={temperature}")

    def propose_goals(self, task_hint: str, world_summary: Dict[str, Any]) -> GoalSpec:
        """Propose goals and subgoals based on task and world state.
        
        Args:
            task_hint: High-level task description
            world_summary: Current world state summary
            
        Returns:
            Goal specification with primary goal, subgoals, and horizon
        """
        try:
            # Create user prompt with context
            user_prompt = self._create_goals_prompt(task_hint, world_summary)
            
            # Call LLM provider
            response = self.provider.complete(
                system=SYSTEM_GOALS,
                user=user_prompt,
                schema=GOALS_SCHEMA,
                temperature=self.temperature
            )
            
            # Convert to dataclass
            return GoalSpec(
                primary=response["primary"],
                subgoals=response["subgoals"],
                horizon=response["horizon"]
            )
            
        except Exception as e:
            logger.warning(f"Goal proposal failed, using fallback: {e}")
            return self._fallback_goals(task_hint)

    def suggest_plan(self, goals: GoalSpec, skills: Sequence[Skill], constraints: Constraints) -> PlanSketch:
        """Suggest high-level plan sketch for achieving goals.
        
        Args:
            goals: Goal specification
            skills: Available skills
            constraints: Planning constraints
            
        Returns:
            Plan sketch with steps and notes
        """
        try:
            # Create user prompt
            user_prompt = self._create_plan_prompt(goals, skills, constraints)
            
            # Call LLM provider
            response = self.provider.complete(
                system=SYSTEM_PLAN,
                user=user_prompt,
                schema=PLAN_SCHEMA,
                temperature=self.temperature
            )
            
            # Convert to dataclass
            steps = [
                PlanStep(
                    t0=step_data["t0"],
                    length=step_data["length"],
                    skill=step_data["skill"],
                    actions_hint=step_data["actions_hint"]
                )
                for step_data in response["steps"]
            ]
            
            return PlanSketch(
                steps=steps,
                notes=response["notes"]
            )
            
        except Exception as e:
            logger.warning(f"Plan suggestion failed, using fallback: {e}")
            return self._fallback_plan(goals.horizon)

    def reweight_preferences(self, transcript: Sequence[Dict[str, Any]], metrics: Dict[str, Any]) -> PreferenceDelta:
        """Adjust preference weights based on performance.
        
        Args:
            transcript: Episode transcript data
            metrics: Performance metrics
            
        Returns:
            Preference weight delta with rationale
        """
        try:
            # Create user prompt
            user_prompt = self._create_prefs_prompt(transcript, metrics)
            
            # Call LLM provider
            response = self.provider.complete(
                system=SYSTEM_PREFS,
                user=user_prompt,
                schema=PREFS_SCHEMA,
                temperature=self.temperature
            )
            
            # Clamp weight to safe range
            weight = max(-self.pref_max, min(self.pref_max, response["weight"]))
            
            if abs(weight - response["weight"]) > 0.001:
                logger.info(f"Clamped preference weight from {response['weight']:.3f} to {weight:.3f}")
            
            return PreferenceDelta(
                weight=weight,
                rationale=response["rationale"]
            )
            
        except Exception as e:
            logger.warning(f"Preference reweighting failed, using fallback: {e}")
            return self._fallback_preferences()

    def critique_episode(self, episode_summary: Dict[str, Any]) -> Critique:
        """Provide critique and suggestions for episode.
        
        Args:
            episode_summary: Episode performance summary
            
        Returns:
            Critique with failure modes and suggestions
        """
        try:
            # Create user prompt
            user_prompt = self._create_critique_prompt(episode_summary)
            
            # Call LLM provider
            response = self.provider.complete(
                system=SYSTEM_CRITIQUE,
                user=user_prompt,
                schema=CRITIQUE_SCHEMA,
                temperature=self.temperature
            )
            
            return Critique(
                failure_modes=response["failure_modes"],
                suggestions=response["suggestions"]
            )
            
        except Exception as e:
            logger.warning(f"Episode critique failed, using fallback: {e}")
            return self._fallback_critique()

    def _create_goals_prompt(self, task_hint: str, world_summary: Dict[str, Any]) -> str:
        """Create user prompt for goal proposal."""
        world_str = json.dumps(world_summary, indent=2)
        return f"""Task: {task_hint}

World Summary:
{world_str}

Please propose clear, achievable goals and subgoals for this task.
Consider the current world state and set a realistic planning horizon."""

    def _create_plan_prompt(self, goals: GoalSpec, skills: Sequence[Skill], constraints: Constraints) -> str:
        """Create user prompt for plan suggestion."""
        skills_str = ", ".join([f"{skill.name}({skill.length})" for skill in skills])
        
        return f"""Goals:
Primary: {goals.primary}
Subgoals: {', '.join(goals.subgoals)}
Horizon: {goals.horizon}

Available Skills: {skills_str}

Constraints:
- Max damage: {constraints.max_damage}
- Max ammo use: {constraints.max_ammo_use}
- Stall threshold: {constraints.stall_thresh}

Please suggest a high-level plan sketch with timesteps and action hints.
Respect all constraints and prioritize safety."""

    def _create_prefs_prompt(self, transcript: Sequence[Dict[str, Any]], metrics: Dict[str, Any]) -> str:
        """Create user prompt for preference adjustment."""
        # Summarize transcript
        transcript_summary = f"Episodes analyzed: {len(transcript)}"
        if transcript:
            avg_steps = sum(ep.get("steps", 0) for ep in transcript) / len(transcript)
            transcript_summary += f", Average steps: {avg_steps:.1f}"
        
        metrics_str = json.dumps(metrics, indent=2)
        
        return f"""Episode Transcript Summary:
{transcript_summary}

Performance Metrics:
{metrics_str}

Please suggest a preference weight adjustment based on this performance data.
Recommend small, conservative adjustments. Positive weights encourage exploration,
negative weights encourage exploitation."""

    def _create_critique_prompt(self, episode_summary: Dict[str, Any]) -> str:
        """Create user prompt for episode critique."""
        summary_str = json.dumps(episode_summary, indent=2)
        
        return f"""Episode Summary:
{summary_str}

Please analyze this episode and provide constructive feedback.
Identify key failure modes and suggest specific improvements.
Focus on actionable insights for better performance."""

    def _fallback_goals(self, task_hint: str) -> GoalSpec:
        """Provide safe fallback goals when LLM fails."""
        return GoalSpec(
            primary=f"Complete task: {task_hint}",
            subgoals=["Navigate safely", "Avoid obstacles", "Reach objective"],
            horizon=20
        )

    def _fallback_plan(self, horizon: int) -> PlanSketch:
        """Provide safe fallback plan when LLM fails."""
        steps = [
            PlanStep(
                t0=0,
                length=horizon // 3,
                skill=None,
                actions_hint=[0, 1]  # Basic actions
            ),
            PlanStep(
                t0=horizon // 3,
                length=horizon // 3,
                skill=None,
                actions_hint=[1, 2]
            ),
            PlanStep(
                t0=2 * horizon // 3,
                length=horizon - 2 * horizon // 3,
                skill=None,
                actions_hint=[0]
            )
        ]
        
        return PlanSketch(
            steps=steps,
            notes="Conservative fallback plan with basic actions"
        )

    def _fallback_preferences(self) -> PreferenceDelta:
        """Provide safe fallback preference delta when LLM fails."""
        return PreferenceDelta(
            weight=0.0,
            rationale="LLM unavailable, maintaining current preferences"
        )

    def _fallback_critique(self) -> Critique:
        """Provide safe fallback critique when LLM fails."""
        return Critique(
            failure_modes=["LLM analysis unavailable"],
            suggestions=["Continue current approach", "Monitor performance metrics"]
        )

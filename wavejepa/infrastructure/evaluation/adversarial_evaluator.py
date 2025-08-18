"""Adversarial self-evaluation system for robustness testing."""

import logging
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from wavejepa.domain.types import LatentGrid, Action, Observation


logger = logging.getLogger(__name__)


class AdversarialEvaluator(nn.Module):
    """Adversarial evaluator that tests agent robustness."""
    
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        device: str = "cpu"
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.device = device
        
        # Adversarial perturbation generator
        self.perturbation_generator = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),  # Bounded perturbations
        )
        
        # Robustness evaluator
        self.robustness_evaluator = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),  # Original + perturbed
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        
        # Failure mode classifier (outputs logits, softmax applied in classify_failure_mode)
        self.failure_classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 5),  # 5 failure modes (logits)
        )
        
        self.to(device)
        logger.info("AdversarialEvaluator initialized")
    
    def generate_adversarial_perturbation(self, latent: LatentGrid, epsilon: float = 0.1) -> LatentGrid:
        """Generate adversarial perturbation for a latent."""
        if isinstance(latent, torch.Tensor):
            latent_tensor = latent.to(self.device)
        else:
            latent_tensor = torch.tensor(latent, device=self.device, dtype=torch.float32)
        
        # Flatten latent
        latent_flat = latent_tensor.view(-1)
        
        # Generate perturbation
        perturbation = self.perturbation_generator(latent_flat)
        perturbation = perturbation * epsilon  # Scale by epsilon
        
        # Apply perturbation
        perturbed_flat = latent_flat + perturbation
        perturbed_latent = perturbed_flat.view(latent_tensor.shape)
        
        return LatentGrid(perturbed_latent)
    
    def evaluate_robustness(self, original_latent: LatentGrid, perturbed_latent: LatentGrid) -> float:
        """Evaluate robustness between original and perturbed latents."""
        if isinstance(original_latent, torch.Tensor):
            orig = original_latent.to(self.device)
        else:
            orig = torch.tensor(original_latent, device=self.device, dtype=torch.float32)
        
        if isinstance(perturbed_latent, torch.Tensor):
            pert = perturbed_latent.to(self.device)
        else:
            pert = torch.tensor(perturbed_latent, device=self.device, dtype=torch.float32)
        
        # Flatten both latents
        orig_flat = orig.view(-1)
        pert_flat = pert.view(-1)
        
        # Concatenate for evaluation
        combined = torch.cat([orig_flat, pert_flat], dim=0)
        
        # Evaluate robustness
        robustness_score = self.robustness_evaluator(combined)
        return robustness_score.item()
    
    def classify_failure_mode(self, latent: LatentGrid) -> Tuple[int, float]:
        """Classify potential failure mode."""
        if isinstance(latent, torch.Tensor):
            latent_tensor = latent.to(self.device)
        else:
            latent_tensor = torch.tensor(latent, device=self.device, dtype=torch.float32)
        
        # Flatten latent
        latent_flat = latent_tensor.view(-1)
        
        # Classify failure mode
        # Ensure a batch dimension for the classifier
        latent_batched = latent_flat.unsqueeze(0)  # (1, latent_dim)
        failure_logits = self.failure_classifier(latent_batched)  # (1, 5)
        # Apply softmax manually to avoid dimension issues
        failure_probs = torch.softmax(failure_logits, dim=-1)  # Use dim=-1 for last dimension
        failure_mode = torch.argmax(failure_probs, dim=-1).item()
        confidence = failure_probs[0, failure_mode].item()
        
        return failure_mode, confidence
    
    def adversarial_loss(self, original_latent: LatentGrid, perturbed_latent: LatentGrid) -> torch.Tensor:
        """Compute adversarial training loss."""
        if isinstance(original_latent, torch.Tensor):
            orig = original_latent.to(self.device)
        else:
            orig = torch.tensor(original_latent, device=self.device, dtype=torch.float32)
        
        if isinstance(perturbed_latent, torch.Tensor):
            pert = perturbed_latent.to(self.device)
        else:
            pert = torch.tensor(perturbed_latent, device=self.device, dtype=torch.float32)
        
        # Flatten both latents
        orig_flat = orig.view(-1)
        pert_flat = pert.view(-1)
        
        # Compute adversarial loss (maximize difference)
        combined = torch.cat([orig_flat, pert_flat], dim=0)
        robustness_score = self.robustness_evaluator(combined)
        
        # Adversarial loss: minimize robustness (make it easier to fool)
        adv_loss = -torch.log(robustness_score + 1e-8)
        
        return adv_loss


class SelfEvaluationSystem:
    """System for continuous self-evaluation and improvement."""
    
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        device: str = "cpu",
        evaluation_interval: int = 1000,
    ):
        self.device = device
        self.evaluation_interval = evaluation_interval
        
        # Adversarial evaluator
        self.adversarial_evaluator = AdversarialEvaluator(
            latent_dim=latent_dim,
            action_dim=action_dim,
            device=device
        )
        
        # Evaluation history
        self.robustness_history: List[float] = []
        self.failure_mode_history: List[int] = []
        self.performance_metrics: Dict[str, List[float]] = {
            "success_rate": [],
            "average_reward": [],
            "episode_length": [],
            "damage_taken": [],
        }
        
        # Improvement suggestions
        self.improvement_suggestions: List[str] = []
        
        logger.info("SelfEvaluationSystem initialized")
    
    def evaluate_episode(self, latents: List[LatentGrid], actions: List[Action], rewards: List[float]) -> Dict[str, float]:
        """Evaluate an episode for robustness and performance."""
        if len(latents) < 2:
            return {}
        
        # Performance metrics
        total_reward = sum(rewards)
        episode_length = len(rewards)
        success_rate = 1.0 if total_reward > 0 else 0.0
        
        # Robustness evaluation
        robustness_scores = []
        failure_modes = []
        
        for i in range(0, len(latents), 10):  # Sample every 10th latent
            latent = latents[i]
            
            # Generate adversarial perturbation
            perturbed_latent = self.adversarial_evaluator.generate_adversarial_perturbation(latent)
            
            # Evaluate robustness
            robustness = self.adversarial_evaluator.evaluate_robustness(latent, perturbed_latent)
            robustness_scores.append(robustness)
            
            # Classify failure mode
            failure_mode, _ = self.adversarial_evaluator.classify_failure_mode(latent)
            failure_modes.append(failure_mode)
        
        # Update history
        self.robustness_history.append(np.mean(robustness_scores))
        self.failure_mode_history.extend(failure_modes)
        self.performance_metrics["success_rate"].append(success_rate)
        self.performance_metrics["average_reward"].append(total_reward / episode_length)
        self.performance_metrics["episode_length"].append(episode_length)
        
        # Generate improvement suggestions
        self._generate_improvement_suggestions()
        
        return {
            "robustness_score": np.mean(robustness_scores),
            "success_rate": success_rate,
            "average_reward": total_reward / episode_length,
            "episode_length": episode_length,
            "failure_mode_diversity": len(set(failure_modes)),
        }
    
    def _generate_improvement_suggestions(self) -> None:
        """Generate improvement suggestions based on evaluation history."""
        if len(self.robustness_history) < 10:
            return
        
        # Analyze recent performance
        recent_robustness = np.mean(self.robustness_history[-10:])
        recent_success = np.mean(self.performance_metrics["success_rate"][-10:])
        
        suggestions = []
        
        if recent_robustness < 0.7:
            suggestions.append("Increase adversarial training to improve robustness")
        
        if recent_success < 0.5:
            suggestions.append("Consider curriculum learning to improve success rate")
        
        # Analyze failure modes
        recent_failures = self.failure_mode_history[-50:]
        if len(recent_failures) > 0:
            failure_counts = np.bincount(recent_failures)
            most_common_failure = np.argmax(failure_counts)
            
            failure_descriptions = [
                "Navigation failure",
                "Combat failure", 
                "Resource management failure",
                "Planning failure",
                "Perception failure"
            ]
            
            suggestions.append(f"Focus on improving {failure_descriptions[most_common_failure]}")
        
        self.improvement_suggestions = suggestions
    
    def get_improvement_suggestions(self) -> List[str]:
        """Get current improvement suggestions."""
        return self.improvement_suggestions.copy()
    
    def get_evaluation_summary(self) -> Dict[str, float]:
        """Get summary of evaluation metrics."""
        if len(self.robustness_history) == 0:
            return {}
        
        return {
            "average_robustness": np.mean(self.robustness_history),
            "robustness_trend": np.mean(self.robustness_history[-10:]) - np.mean(self.robustness_history[-20:-10]),
            "average_success_rate": np.mean(self.performance_metrics["success_rate"]),
            "average_reward": np.mean(self.performance_metrics["average_reward"]),
            "average_episode_length": np.mean(self.performance_metrics["episode_length"]),
        }

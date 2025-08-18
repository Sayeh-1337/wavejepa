"""Hierarchical skill discovery for superintelligence."""

import logging
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import numpy as np

from wavejepa.domain.types import Action, LatentGrid, Skill


logger = logging.getLogger(__name__)


class SkillAutoencoder(nn.Module):
    """Autoencoder for discovering reusable skills."""
    
    def __init__(
        self,
        latent_dim: int,
        skill_dim: int = 32,
        hidden_dim: int = 128,
        device: str = "cpu"
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.skill_dim = skill_dim
        self.device = device
        
        # Encoder: latent -> skill
        self.encoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, skill_dim),
        )
        
        # Decoder: skill -> latent
        self.decoder = nn.Sequential(
            nn.Linear(skill_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        # Skill predictor: current latent + skill -> next latent
        self.skill_predictor = nn.Sequential(
            nn.Linear(latent_dim + skill_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        self.to(device)
    
    def encode_skill(self, latents: List[LatentGrid]) -> torch.Tensor:
        """Encode a sequence of latents into a skill."""
        if len(latents) == 0:
            return torch.zeros(self.skill_dim, device=self.device)
        
        # Concatenate all latents
        latent_tensors = []
        for latent in latents:
            if isinstance(latent, torch.Tensor):
                latent_tensors.append(latent.view(-1))
            else:
                latent_tensors.append(torch.tensor(latent, device=self.device).view(-1))
        
        latent_batch = torch.stack(latent_tensors)
        
        # Encode to skill
        skill = self.encoder(latent_batch)
        return skill.mean(dim=0)  # Average over sequence
    
    def decode_skill(self, skill: torch.Tensor) -> torch.Tensor:
        """Decode skill back to latent representation."""
        return self.decoder(skill)
    
    def predict_with_skill(self, current_latent: LatentGrid, skill: torch.Tensor) -> LatentGrid:
        """Predict next latent using skill."""
        if isinstance(current_latent, torch.Tensor):
            current = current_latent.view(-1)
        else:
            current = torch.tensor(current_latent, device=self.device).view(-1)
        
        # Concatenate current latent and skill
        combined = torch.cat([current, skill], dim=0)
        
        # Predict next latent
        next_latent = self.skill_predictor(combined)
        
        return LatentGrid(next_latent.view(current_latent.shape))


class HierarchicalSkillLibrary:
    """Hierarchical skill library with automatic discovery."""
    
    def __init__(
        self,
        latent_dim: int = 64 * 10 * 10,
        skill_dim: int = 32,
        max_skills: int = 100,
        min_skill_length: int = 3,
        max_skill_length: int = 20,
        device: str = "cpu"
    ):
        self.skill_dim = skill_dim
        self.max_skills = max_skills
        self.min_skill_length = min_skill_length
        self.max_skill_length = max_skill_length
        self.device = device
        
        # Skill autoencoder
        self.autoencoder = SkillAutoencoder(
            latent_dim=latent_dim,
            skill_dim=skill_dim,
            device=device
        )
        
        # Skill library
        self.skills: List[Skill] = []
        self.skill_embeddings: List[torch.Tensor] = []
        self.skill_usage_count: List[int] = []
        
        # Episode buffer for skill discovery
        self.episode_buffer: deque = deque(maxlen=1000)
        
        # Skill discovery parameters
        self.similarity_threshold = 0.8
        self.usage_threshold = 5
        
        logger.info(
            f"HierarchicalSkillLibrary initialized with {max_skills} max skills, latent_dim={latent_dim}"
        )
    
    def add_episode(self, latents: List[LatentGrid], actions: List[Action]) -> None:
        """Add episode for skill discovery."""
        if len(latents) < self.min_skill_length:
            return
        
        # Store episode
        self.episode_buffer.append((latents, actions))
        
        # Discover new skills
        self._discover_skills()
    
    def _discover_skills(self) -> None:
        """Discover new skills from episode buffer."""
        if len(self.episode_buffer) < 10:
            return
        
        # Extract subsequences for skill discovery
        subsequences = []
        
        for latents, actions in self.episode_buffer:
            for start in range(0, len(latents) - self.min_skill_length + 1):
                for length in range(self.min_skill_length, min(self.max_skill_length, len(latents) - start + 1)):
                    sub_latents = latents[start:start + length]
                    sub_actions = actions[start:start + length]
                    
                    # Check if this subsequence is useful (has some structure)
                    if self._is_useful_subsequence(sub_latents, sub_actions):
                        subsequences.append((sub_latents, sub_actions))
        
        # Encode subsequences to skills
        for sub_latents, sub_actions in subsequences:
            skill_embedding = self.autoencoder.encode_skill(sub_latents)
            
            # Check if this skill is novel
            if self._is_novel_skill(skill_embedding):
                # Create new skill
                skill = Skill(
                    name=f"skill_{len(self.skills)}",
                    length=len(sub_latents),
                    embedding=skill_embedding.detach().cpu().numpy(),
                    actions=sub_actions,
                    latents=sub_latents
                )
                
                self.skills.append(skill)
                self.skill_embeddings.append(skill_embedding)
                self.skill_usage_count.append(0)
                
                # Prune if too many skills
                if len(self.skills) > self.max_skills:
                    self._prune_skills()
    
    def _is_useful_subsequence(self, latents: List[LatentGrid], actions: List[Action]) -> bool:
        """Check if subsequence has useful structure."""
        if len(latents) < 3:
            return False
        
        # Check for non-random patterns
        latent_changes = []
        for i in range(1, len(latents)):
            if isinstance(latents[i], torch.Tensor) and isinstance(latents[i-1], torch.Tensor):
                change = torch.norm(latents[i] - latents[i-1]).item()
                latent_changes.append(change)
            else:
                # Convert to tensors if needed
                lat1 = torch.tensor(latents[i-1], device=self.device) if not isinstance(latents[i-1], torch.Tensor) else latents[i-1]
                lat2 = torch.tensor(latents[i], device=self.device) if not isinstance(latents[i], torch.Tensor) else latents[i]
                change = torch.norm(lat2 - lat1).item()
                latent_changes.append(change)
        
        # Check if there's significant change
        if len(latent_changes) > 0:
            avg_change = np.mean(latent_changes)
            return avg_change > 0.1  # Threshold for meaningful change
        
        return False
    
    def _is_novel_skill(self, skill_embedding: torch.Tensor) -> bool:
        """Check if skill is novel compared to existing skills."""
        if len(self.skill_embeddings) == 0:
            return True
        
        # Compute similarity with existing skills
        similarities = []
        for existing_embedding in self.skill_embeddings:
            similarity = F.cosine_similarity(
                skill_embedding.unsqueeze(0),
                existing_embedding.unsqueeze(0)
            ).item()
            similarities.append(similarity)
        
        # Check if max similarity is below threshold
        max_similarity = max(similarities)
        return max_similarity < self.similarity_threshold
    
    def _prune_skills(self) -> None:
        """Prune least used skills."""
        if len(self.skills) <= self.max_skills // 2:
            return
        
        # Sort by usage count
        skill_indices = list(range(len(self.skills)))
        skill_indices.sort(key=lambda i: self.skill_usage_count[i])
        
        # Remove least used skills
        num_to_remove = len(self.skills) - self.max_skills
        indices_to_remove = skill_indices[:num_to_remove]
        
        # Remove in reverse order to maintain indices
        for idx in sorted(indices_to_remove, reverse=True):
            del self.skills[idx]
            del self.skill_embeddings[idx]
            del self.skill_usage_count[idx]
    
    def get_relevant_skills(self, current_latent: LatentGrid, num_skills: int = 5) -> List[Skill]:
        """Get most relevant skills for current state."""
        if len(self.skills) == 0:
            return []
        
        # Encode current latent
        if isinstance(current_latent, torch.Tensor):
            current_flat = current_latent.view(-1)
        else:
            current_flat = torch.tensor(current_latent, device=self.device).view(-1)
        
        # Compute similarities with all skills
        similarities = []
        for skill_embedding in self.skill_embeddings:
            similarity = F.cosine_similarity(
                current_flat.unsqueeze(0),
                skill_embedding.unsqueeze(0)
            ).item()
            similarities.append(similarity)
        
        # Get top skills
        skill_indices = np.argsort(similarities)[-num_skills:][::-1]
        relevant_skills = [self.skills[i] for i in skill_indices]
        
        # Update usage counts
        for i in skill_indices:
            self.skill_usage_count[i] += 1
        
        return relevant_skills
    
    def train_autoencoder(self, latents: List[LatentGrid]) -> float:
        """Train the skill autoencoder."""
        if len(latents) < 2:
            return 0.0
        
        # Prepare training data
        latent_tensors = []
        for latent in latents:
            if isinstance(latent, torch.Tensor):
                latent_tensors.append(latent.view(-1))
            else:
                latent_tensors.append(torch.tensor(latent, device=self.device).view(-1))
        
        latent_batch = torch.stack(latent_tensors)
        
        # Autoencoder loss
        encoded = self.autoencoder.encoder(latent_batch)
        decoded = self.autoencoder.decoder(encoded)
        recon_loss = F.mse_loss(decoded, latent_batch)
        
        # Skill prediction loss
        if len(latent_tensors) >= 2:
            current_latents = latent_batch[:-1]
            next_latents = latent_batch[1:]
            
            # Encode skills
            skills = self.autoencoder.encoder(current_latents)
            
            # Predict next latents
            combined = torch.cat([current_latents, skills], dim=1)
            pred_next = self.autoencoder.skill_predictor(combined)
            pred_loss = F.mse_loss(pred_next, next_latents)
            
            total_loss = recon_loss + pred_loss
        else:
            total_loss = recon_loss
        
        return total_loss.item()
    
    def get_skill_statistics(self) -> Dict[str, any]:
        """Get statistics about the skill library."""
        if len(self.skills) == 0:
            return {"num_skills": 0}
        
        skill_lengths = [skill.length for skill in self.skills]
        usage_counts = self.skill_usage_count
        
        return {
            "num_skills": len(self.skills),
            "avg_skill_length": np.mean(skill_lengths),
            "max_skill_length": max(skill_lengths),
            "min_skill_length": min(skill_lengths),
            "avg_usage_count": np.mean(usage_counts),
            "most_used_skill": np.argmax(usage_counts) if usage_counts else None,
            "least_used_skill": np.argmin(usage_counts) if usage_counts else None,
        }

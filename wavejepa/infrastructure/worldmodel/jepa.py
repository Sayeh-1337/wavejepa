"""JEPA loss and EMA target encoder implementation."""

import logging
from typing import List, Dict
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavejepa.domain.interfaces import Encoder
from wavejepa.domain.types import LatentGrid


logger = logging.getLogger(__name__)


class JEPALoss(nn.Module):
    """Joint Embedding Predictive Architecture loss."""

    def __init__(
        self,
        prediction_steps: List[int],
        device: str = "cpu",
        temperature: float = 0.1,
    ) -> None:
        """Initialize JEPA loss.
        
        Args:
            prediction_steps: List of prediction horizons
            device: Device for computations
            temperature: Temperature for cosine similarity
        """
        super().__init__()
        
        self.prediction_steps = prediction_steps
        self.device = device
        self.temperature = temperature
        
        logger.info(f"JEPA loss initialized for steps: {prediction_steps}")

    def compute_loss(
        self,
        predicted_latents: List[Dict[int, LatentGrid]],
        target_latents: List[LatentGrid],
        next_target_latents: List[LatentGrid] = None,
    ) -> torch.Tensor:
        """Compute JEPA loss.
        
        Args:
            predicted_latents: List of prediction dictionaries (step -> latent)
            target_latents: List of target latents (current observations)
            next_target_latents: List of next target latents (next observations) - CRITICAL BUGFIX
            
        Returns:
            JEPA loss tensor
        """
        total_loss = 0.0
        num_losses = 0
        
        # Use next_target_latents if provided (bugfix), otherwise fall back to current targets
        actual_targets = next_target_latents if next_target_latents is not None else target_latents
        
        for pred_dict, target in zip(predicted_latents, actual_targets):
            for step in self.prediction_steps:
                if step in pred_dict:
                    pred = pred_dict[step]
                    loss = self._cosine_loss(pred, target)
                    total_loss += loss
                    num_losses += 1
        
        if num_losses > 0:
            return total_loss / num_losses
        else:
            return torch.tensor(0.0, device=self.device)

    def _cosine_loss(self, pred: LatentGrid, target: LatentGrid) -> torch.Tensor:
        """Compute cosine distance loss."""
        # Flatten latents
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Normalize
        pred_norm = F.normalize(pred_flat, p=2, dim=0)
        target_norm = F.normalize(target_flat, p=2, dim=0)
        
        # Cosine similarity
        cosine_sim = torch.dot(pred_norm, target_norm)
        
        # Convert to loss (1 - cosine_similarity)
        loss = 1.0 - cosine_sim
        
        return loss


class EMATargetEncoder:
    """Exponential Moving Average target encoder for JEPA."""

    def __init__(
        self,
        encoder: Encoder,
        tau: float = 0.99,
        device: str = "cpu",
    ) -> None:
        """Initialize EMA target encoder.
        
        Args:
            encoder: Source encoder to track
            tau: EMA decay factor
            device: Device for computations
        """
        self.encoder = encoder
        self.tau = tau
        self.device = device
        
        # Create target encoder as deep copy
        self.target_encoder = copy.deepcopy(encoder)
        
        # Freeze target encoder parameters
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        
        logger.info(f"EMA target encoder initialized with tau={tau}")

    def update(self) -> None:
        """Update target encoder with EMA."""
        with torch.no_grad():
            for target_param, source_param in zip(
                self.target_encoder.parameters(),
                self.encoder.parameters()
            ):
                target_param.data.mul_(self.tau).add_(
                    source_param.data, alpha=1.0 - self.tau
                )

    def encode(self, observation) -> LatentGrid:
        """Encode using target encoder."""
        return self.target_encoder.encode(observation)

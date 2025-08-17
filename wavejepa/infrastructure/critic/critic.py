"""Critic implementation for value and intrinsic cost prediction."""

import logging
from typing import Tuple

import torch
import torch.nn as nn

from wavejepa.config.schemas import CriticConfig, GridConfig
from wavejepa.domain.interfaces import Critic
from wavejepa.domain.types import LatentGrid, Value, IntrinsicCost


logger = logging.getLogger(__name__)


class ValueCritic(nn.Module, Critic):
    """Critic that predicts value and immediate intrinsic cost."""

    def __init__(
        self,
        critic_config: CriticConfig,
        grid_config: GridConfig,
        device: str = "cpu",
    ) -> None:
        """Initialize value critic."""
        super().__init__()
        
        self.config = critic_config
        self.grid_config = grid_config
        self.device = device
        
        # Input dimensions
        self.input_dim = grid_config.channels * grid_config.height * grid_config.width
        
        # Build networks
        self.feature_extractor = self._build_feature_extractor()
        self.value_head = self._build_value_head()
        self.ic_head = self._build_ic_head()
        
        self.to(device)
        
        logger.info(f"ValueCritic initialized with input dim {self.input_dim}")

    def _get_activation(self) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "leaky_relu": nn.LeakyReLU(),
        }
        return activations.get(self.config.activation, nn.ReLU())

    def _build_feature_extractor(self) -> nn.Module:
        """Build shared feature extractor."""
        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.config.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(),
                nn.Dropout(self.config.dropout),
            ])
            prev_dim = hidden_dim
        
        return nn.Sequential(*layers)

    def _build_value_head(self) -> nn.Module:
        """Build value prediction head."""
        if self.config.hidden_dims:
            input_dim = self.config.hidden_dims[-1]
        else:
            input_dim = self.input_dim
        
        return nn.Linear(input_dim, 1)

    def _build_ic_head(self) -> nn.Module:
        """Build intrinsic cost prediction head."""
        if self.config.hidden_dims:
            input_dim = self.config.hidden_dims[-1]
        else:
            input_dim = self.input_dim
        
        return nn.Linear(input_dim, 1)

    def _process_latent(self, latent: LatentGrid) -> torch.Tensor:
        """Process latent grid to flat tensor."""
        if isinstance(latent, torch.Tensor):
            # Preserve the original tensor's device
            latent_tensor = latent
        else:
            # Convert other types to tensor on the critic's device
            latent_tensor = torch.tensor(latent, device=self.device, dtype=torch.float32)
        
        # Flatten
        if latent_tensor.dim() == 3:  # Single latent
            return latent_tensor.view(-1)
        elif latent_tensor.dim() == 4:  # Batch of latents
            return latent_tensor.view(latent_tensor.shape[0], -1)
        else:
            raise ValueError(f"Invalid latent shape: {latent_tensor.shape}")

    def value(self, latent: LatentGrid) -> Value:
        """Predict value from latent."""
        latent_flat = self._process_latent(latent)
        
        if latent_flat.dim() == 1:
            latent_flat = latent_flat.unsqueeze(0)
        
        features = self.feature_extractor(latent_flat)
        value_pred = self.value_head(features)
        
        return float(value_pred.squeeze().item())

    def immediate_ic(self, latent: LatentGrid) -> IntrinsicCost:
        """Predict immediate intrinsic cost from latent."""
        latent_flat = self._process_latent(latent)
        
        if latent_flat.dim() == 1:
            latent_flat = latent_flat.unsqueeze(0)
        
        features = self.feature_extractor(latent_flat)
        ic_pred = self.ic_head(features)
        
        return float(ic_pred.squeeze().item())

    def forward(self, latent: LatentGrid) -> Tuple[Value, IntrinsicCost]:
        """Predict both value and immediate intrinsic cost."""
        latent_flat = self._process_latent(latent)
        
        if latent_flat.dim() == 1:
            latent_flat = latent_flat.unsqueeze(0)
        
        features = self.feature_extractor(latent_flat)
        value_pred = self.value_head(features)
        ic_pred = self.ic_head(features)
        
        return (
            float(value_pred.squeeze().item()),
            float(ic_pred.squeeze().item())
        )

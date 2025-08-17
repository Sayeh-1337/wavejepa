"""Convolutional encoder for vision-based observations."""

import logging
from typing import Tuple

import torch
import torch.nn as nn

from wavejepa.config.schemas import PerceptionConfig, GridConfig
from wavejepa.domain.interfaces import Encoder
from wavejepa.domain.types import Observation, LatentGrid


logger = logging.getLogger(__name__)


class ConvEncoder(nn.Module, Encoder):
    """Convolutional encoder for image observations."""

    def __init__(
        self,
        perception_config: PerceptionConfig,
        grid_config: GridConfig,
        device: str = "cpu",
    ) -> None:
        """Initialize convolutional encoder."""
        super().__init__()
        
        self.perception_config = perception_config
        self.grid_config = grid_config
        self.device = device
        
        # Input dimensions
        self.input_channels = perception_config.input_channels or 3
        self.input_height = perception_config.input_height or 64
        self.input_width = perception_config.input_width or 64
        
        # Output dimensions
        self.output_channels = grid_config.channels
        self.output_height = grid_config.height
        self.output_width = grid_config.width
        
        # Build network
        self.conv_layers = self._build_conv_layers()
        self.adaptive_pool = nn.AdaptiveAvgPool2d((self.output_height, self.output_width))
        self.channel_proj = nn.Conv2d(
            self._get_conv_output_channels(), 
            self.output_channels, 
            kernel_size=1
        )
        
        self.to(device)
        
        logger.info(
            f"ConvEncoder initialized: "
            f"({self.input_channels}, {self.input_height}, {self.input_width}) -> "
            f"({self.output_channels}, {self.output_height}, {self.output_width})"
        )

    def _build_conv_layers(self) -> nn.Module:
        """Build convolutional layers."""
        layers = []
        in_channels = self.input_channels
        
        # Standard conv architecture
        conv_channels = [32, 64, 128, 256]
        
        for out_channels in conv_channels:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        
        return nn.Sequential(*layers)

    def _get_conv_output_channels(self) -> int:
        """Get number of channels after conv layers."""
        return 256  # From _build_conv_layers

    def encode(self, observation: Observation) -> LatentGrid:
        """Encode observation to latent grid."""
        if isinstance(observation, torch.Tensor):
            obs_tensor = observation.to(self.device)
        else:
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        if obs_tensor.dim() == 3:
            obs_tensor = obs_tensor.unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            features = self.conv_layers(obs_tensor)
            pooled = self.adaptive_pool(features)
            latent_grid = self.channel_proj(pooled)
            
            if latent_grid.shape[0] == 1:
                latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)

    def forward(self, observation: Observation) -> LatentGrid:
        """Forward pass with gradients."""
        if isinstance(observation, torch.Tensor):
            # Preserve the original tensor's device
            obs_tensor = observation
        else:
            # Convert other types to tensor on the encoder's device
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        if obs_tensor.dim() == 3:
            obs_tensor = obs_tensor.unsqueeze(0)
        
        features = self.conv_layers(obs_tensor)
        pooled = self.adaptive_pool(features)
        latent_grid = self.channel_proj(pooled)
        
        if latent_grid.shape[0] == 1:
            latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return (self.output_channels, self.output_height, self.output_width)

"""Neural Cellular Automata world model implementation."""

import logging
from typing import List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from wavejepa.config.schemas import WorldModelConfig, GridConfig
from wavejepa.domain.interfaces import WorldModel
from wavejepa.domain.types import Action, ActionSequence, LatentGrid
from wavejepa.infrastructure.perception.adapters import MultiActionEmbed


logger = logging.getLogger(__name__)


class NeuralCA(nn.Module, WorldModel):
    """Neural Cellular Automata world model."""

    def __init__(
        self,
        world_model_config: WorldModelConfig,
        grid_config: GridConfig,
        device: str = "cpu",
        multi_binary: bool = False,
        n_buttons: int = 7,
    ) -> None:
        """Initialize Neural CA."""
        super().__init__()
        
        self.config = world_model_config
        self.grid_config = grid_config
        self.device = device
        self.multi_binary = multi_binary
        self.n_buttons = n_buttons
        
        # Grid dimensions
        self.channels = grid_config.channels
        self.height = grid_config.height
        self.width = grid_config.width
        
        # CA parameters
        self.ca_steps = world_model_config.ca_steps
        self.perception_kernel_size = world_model_config.perception_kernel_size
        self.update_hidden_dim = world_model_config.update_hidden_dim
        
        # Action embedding
        self.action_dim = world_model_config.action_dim
        self.action_embedding_dim = world_model_config.action_embedding_dim
        
        # Build CA components
        self.perception = self._build_perception()
        self.update_net = self._build_update_network()
        
        # Action embedding - support both discrete and multi-binary
        if multi_binary:
            self.action_embedding = MultiActionEmbed(n_buttons, self.action_embedding_dim, self.height, self.width)
        else:
            self.action_embedding = nn.Embedding(self.action_dim, self.action_embedding_dim)
        
        self.to(device)
        
        logger.info(
            f"NeuralCA initialized: {self.channels}x{self.height}x{self.width}, "
            f"{self.ca_steps} steps, multi_binary={multi_binary}"
        )

    def _build_perception(self) -> nn.Module:
        """Build perception module (3x3 convolution)."""
        return nn.Conv2d(
            self.channels,
            self.channels * 9,  # 3x3 neighborhood for each channel
            kernel_size=self.perception_kernel_size,
            padding=self.perception_kernel_size // 2,
            bias=False
        )

    def _build_update_network(self) -> nn.Module:
        """Build update network (1x1 MLP)."""
        input_dim = self.channels * 9 + self.action_embedding_dim
        
        return nn.Sequential(
            nn.Conv2d(input_dim, self.update_hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.update_hidden_dim, self.channels, kernel_size=1),
        )

    def _ca_step(self, state: torch.Tensor, action_embedding: torch.Tensor) -> torch.Tensor:
        """Single CA update step."""
        batch_size = state.shape[0]
        
        # Perception: extract 3x3 neighborhoods
        perceived = self.perception(state)
        
        # Handle action embedding based on whether it already has spatial dimensions
        if action_embedding.dim() == 4:
            # Already has spatial dimensions (multi-binary case)
            action_spatial = action_embedding
        else:
            # Need to broadcast to spatial dimensions (discrete case)
            action_spatial = action_embedding.unsqueeze(-1).unsqueeze(-1)
            action_spatial = action_spatial.expand(-1, -1, self.height, self.width)
        
        # Concatenate perception and action
        combined = torch.cat([perceived, action_spatial], dim=1)
        
        # Update rule
        delta = self.update_net(combined)
        
        # Apply update with residual connection
        new_state = state + delta
        
        return new_state

    def predict(self, latent: LatentGrid, action: Union[Action, np.ndarray, list], steps: int = 1) -> LatentGrid:
        """Predict future state."""
        if isinstance(latent, torch.Tensor):
            state = latent.to(self.device)
        else:
            state = torch.tensor(latent, device=self.device, dtype=torch.float32)
        
        # Add batch dimension if needed
        if state.dim() == 3:
            state = state.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False
        
        # Handle action embedding based on mode
        if self.multi_binary:
            # Multi-binary action embedding
            if isinstance(action, (int, np.integer)):
                # Convert discrete to multi-hot for compatibility
                action_vec = torch.zeros(self.n_buttons, device=self.device)
                if action < self.n_buttons:
                    action_vec[action] = 1.0
                action_tensor = action_vec.unsqueeze(0)  # (1, n_buttons)
            elif isinstance(action, torch.Tensor):
                # Preserve the original tensor's device
                action_tensor = action
                if action_tensor.dim() == 1:
                    action_tensor = action_tensor.unsqueeze(0)  # (1, n_buttons)
            else:
                # Convert other types to tensor on the same device as state
                action_tensor = torch.tensor(action, device=state.device, dtype=torch.float32)
                if action_tensor.dim() == 1:
                    action_tensor = action_tensor.unsqueeze(0)  # (1, n_buttons)
            
            action_emb = self.action_embedding(action_tensor)  # (1, action_embedding_dim, height, width)
        else:
            # Discrete action embedding (original)
            if isinstance(action, torch.Tensor):
                action_tensor = action.to(self.device)
            else:
                action_tensor = torch.tensor(action, device=self.device, dtype=torch.long)
            
            if action_tensor.dim() == 0:
                action_tensor = action_tensor.unsqueeze(0)
            
            action_emb = self.action_embedding(action_tensor)  # (1, action_embedding_dim)
            # Expand to spatial dimensions
            action_emb = action_emb.unsqueeze(-1).unsqueeze(-1)  # (1, action_embedding_dim, 1, 1)
            action_emb = action_emb.expand(-1, -1, self.height, self.width)
        
        # Run CA for specified steps
        current_state = state
        for _ in range(steps):
            current_state = self._ca_step(current_state, action_emb)
        
        # Remove batch dimension if added
        if squeeze_batch:
            current_state = current_state.squeeze(0)
        
        return LatentGrid(current_state)

    def rollout(self, latent: LatentGrid, actions: ActionSequence) -> List[LatentGrid]:
        """Rollout sequence of actions."""
        states = []
        current_state = latent
        
        for action in actions:
            current_state = self.predict(current_state, action, steps=self.ca_steps)
            states.append(current_state)
        
        return states

    def forward(self, latent: LatentGrid, action: Action, steps: int = 1) -> LatentGrid:
        """Forward pass for training."""
        return self.predict(latent, action, steps)

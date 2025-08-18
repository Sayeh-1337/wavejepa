"""Meta-learning Neural CA with hypernetworks for self-improvement."""

import logging
from typing import List, Dict, Tuple, Optional
import copy
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavejepa.config.schemas import WorldModelConfig, GridConfig
from wavejepa.domain.interfaces import WorldModel
from wavejepa.domain.types import Action, ActionSequence, LatentGrid


logger = logging.getLogger(__name__)


class HyperNetwork(nn.Module):
    """Hypernetwork that generates weights for the main network."""
    
    def __init__(
        self,
        input_dim: int,
        target_shapes: List[Tuple[int, ...]],
        hidden_dim: int = 512,
        device: str = "cpu"
    ):
        super().__init__()
        self.target_shapes = target_shapes
        self.device = device
        
        # Meta-learner network
        self.meta_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Weight generators for each target layer
        self.weight_generators = nn.ModuleList()
        for shape in target_shapes:
            total_params = shape.numel()  # Calculate total number of parameters
            generator = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, total_params),
            )
            self.weight_generators.append(generator)
        
        self.to(device)
    
    def forward(self, context: torch.Tensor) -> List[torch.Tensor]:
        """Generate weights for target network."""
        encoded = self.meta_encoder(context)
        weights = []
        
        for i, (generator, shape) in enumerate(zip(self.weight_generators, self.target_shapes)):
            flat_weights = generator(encoded)
            # Handle batched context - take mean across batch dimension
            if flat_weights.dim() > 1:
                flat_weights = flat_weights.mean(dim=0)
            weights.append(flat_weights.view(shape))
        
        return weights


class MetaNeuralCA(nn.Module, WorldModel):
    """Meta-learning Neural CA that can adapt its dynamics."""
    
    def __init__(
        self,
        world_model_config: WorldModelConfig,
        grid_config: GridConfig,
        device: str = "cpu",
        multi_binary: bool = False,
        n_buttons: int = 7,
        meta_context_dim: int = 128,
    ):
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
        
        # Meta-learning components
        self.meta_context_dim = meta_context_dim
        
        # Context encoder for meta-learning
        self.context_encoder = nn.Sequential(
            nn.Linear(self.channels * self.height * self.width, meta_context_dim),
            nn.ReLU(),
            nn.Linear(meta_context_dim, meta_context_dim),
        )
        
        # Base network architecture (for weight generation)
        self.base_perception = nn.Conv2d(
            self.channels, 
            self.channels * 9,  # 3x3 neighborhood
            kernel_size=3, 
            padding=1
        )
        self.base_update = nn.Conv2d(
            self.channels * 9 + self.action_embedding_dim,
            self.channels,
            kernel_size=1
        )
        
        # Hypernetwork for generating weights
        target_shapes = [
            self.base_perception.weight.shape,
            self.base_perception.bias.shape,
            self.base_update.weight.shape,
            self.base_update.bias.shape,
        ]
        
        self.hypernetwork = HyperNetwork(
            input_dim=meta_context_dim,
            target_shapes=target_shapes,
            hidden_dim=512,
            device=device
        )
        
        # Action embedding
        if multi_binary:
            self.action_embedding = nn.Linear(n_buttons, self.action_embedding_dim)
        else:
            self.action_embedding = nn.Embedding(self.action_dim, self.action_embedding_dim)
        
        # Meta-learning state
        self.current_context = None
        self.current_weights = None
        
        self.to(device)
        logger.info(f"MetaNeuralCA initialized with meta_context_dim={meta_context_dim}")
    
    def update_meta_context(self, latent: LatentGrid) -> None:
        """Update meta-learning context from current state."""
        if isinstance(latent, torch.Tensor):
            state = latent.to(self.device)
        else:
            state = torch.tensor(latent, device=self.device, dtype=torch.float32)
        
        # Handle batch dimension
        if state.dim() == 3:
            state = state.unsqueeze(0)  # Add batch dimension
        elif state.dim() == 4:
            pass  # Already has batch dimension
        else:
            raise ValueError(f"Unexpected state dimensions: {state.shape}")
        
        # Flatten state for context encoding
        batch_size = state.shape[0]
        state_flat = state.view(batch_size, -1)  # Flatten spatial dimensions
        
        # Check if the flattened size matches expected input size
        expected_size = self.channels * self.height * self.width
        actual_size = state_flat.shape[1]
        
        if actual_size != expected_size:
            # Resize to expected size (this handles different grid configurations)
            if actual_size > expected_size:
                # Truncate if too large
                state_flat = state_flat[:, :expected_size]
            else:
                # Pad with zeros if too small
                padding = torch.zeros(batch_size, expected_size - actual_size, device=self.device)
                state_flat = torch.cat([state_flat, padding], dim=1)
        
        # Encode context
        context = self.context_encoder(state_flat)
        self.current_context = context
        
        # Generate new weights
        weights = self.hypernetwork(context)
        self.current_weights = weights
    
    def _ca_step_with_meta_weights(self, state: torch.Tensor, action_embedding: torch.Tensor) -> torch.Tensor:
        """Single CA step using meta-generated weights."""
        if self.current_weights is None:
            # Fallback to base weights
            return self._ca_step_base(state, action_embedding)
        
        batch_size = state.shape[0]
        
        # Apply meta-generated weights to perception
        perceived = F.conv2d(
            state, 
            self.current_weights[0], 
            bias=self.current_weights[1],
            padding=1
        )
        
        # Handle action embedding
        if action_embedding.dim() == 4:
            action_spatial = action_embedding
        else:
            action_spatial = action_embedding.unsqueeze(-1).unsqueeze(-1)
            action_spatial = action_spatial.expand(-1, -1, self.height, self.width)
        
        # Concatenate and apply meta-generated weights to update
        combined = torch.cat([perceived, action_spatial], dim=1)
        delta = F.conv2d(
            combined,
            self.current_weights[2],
            bias=self.current_weights[3]
        )
        
        # Residual update
        new_state = state + delta
        return new_state
    
    def _ca_step_base(self, state: torch.Tensor, action_embedding: torch.Tensor) -> torch.Tensor:
        """Base CA step using fixed weights."""
        batch_size = state.shape[0]
        
        # Perception: extract 3x3 neighborhoods
        perceived = self.base_perception(state)
        
        # Handle action embedding
        if action_embedding.dim() == 4:
            action_spatial = action_embedding
        else:
            action_spatial = action_embedding.unsqueeze(-1).unsqueeze(-1)
            action_spatial = action_spatial.expand(-1, -1, self.height, self.width)
        
        # Concatenate and update
        combined = torch.cat([perceived, action_spatial], dim=1)
        delta = self.base_update(combined)
        
        # Residual update
        new_state = state + delta
        return new_state
    
    def predict(self, latent: LatentGrid, action: Action, steps: int = 1) -> LatentGrid:
        """Predict future state with meta-learning."""
        # Update meta context
        self.update_meta_context(latent)
        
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
            if isinstance(action, (int, list, tuple, np.ndarray)):
                action_tensor = torch.tensor(action, device=self.device, dtype=torch.float32)
                if action_tensor.dim() == 1:
                    action_tensor = action_tensor.unsqueeze(0)
            else:
                action_tensor = action.to(dtype=torch.float32)
                if action_tensor.dim() == 1:
                    action_tensor = action_tensor.unsqueeze(0)
            
            action_emb = self.action_embedding(action_tensor)
            # Reshape for spatial broadcasting: (batch, features) -> (batch, features, 1, 1)
            action_emb = action_emb.unsqueeze(-1).unsqueeze(-1)
            # Expand to match spatial dimensions
            action_emb = action_emb.expand(-1, -1, self.height, self.width)
        else:
            # Discrete action embedding
            if isinstance(action, torch.Tensor):
                action_tensor = action.to(self.device)
            else:
                action_tensor = torch.tensor(action, device=self.device, dtype=torch.long)
            
            if action_tensor.dim() == 0:
                action_tensor = action_tensor.unsqueeze(0)
            
            action_emb = self.action_embedding(action_tensor)
            action_emb = action_emb.unsqueeze(-1).unsqueeze(-1)
            action_emb = action_emb.expand(-1, -1, self.height, self.width)
        
        # Run CA for specified steps
        current_state = state
        for _ in range(steps):
            current_state = self._ca_step_with_meta_weights(current_state, action_emb)
        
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
    
    def meta_loss(self, latents: List[LatentGrid], actions: List[Action]) -> torch.Tensor:
        """Meta-learning loss for adapting dynamics."""
        if len(latents) < 2:
            return torch.tensor(0.0, device=self.device)
        
        total_loss = 0.0
        
        for i in range(len(latents) - 1):
            # Update context from current state
            self.update_meta_context(latents[i])
            
            # Predict next state
            pred_next = self.predict(latents[i], actions[i], steps=1)
            
            # Compare with actual next state
            actual_next = latents[i + 1]
            
            # Compute loss
            if isinstance(pred_next, torch.Tensor) and isinstance(actual_next, torch.Tensor):
                loss = F.mse_loss(pred_next, actual_next)
            else:
                pred_tensor = torch.tensor(pred_next, device=self.device)
                actual_tensor = torch.tensor(actual_next, device=self.device)
                loss = F.mse_loss(pred_tensor, actual_tensor)
            
            total_loss += loss
        
        return total_loss / (len(latents) - 1)

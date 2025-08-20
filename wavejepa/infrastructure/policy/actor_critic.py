"""Actor-critic policy for Mode-1 reactive control."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np


class ActorCriticPolicy(nn.Module):
    """Actor-critic policy for discrete and multi-binary actions."""
    
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = "relu",
        action_type: str = "discrete",
        multi_binary: bool = False,
        n_buttons: int = 0
    ):
        super().__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.activation = activation
        self.action_type = action_type
        self.multi_binary = multi_binary
        self.n_buttons = n_buttons
        
        # Shared feature layers
        self.shared_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.shared_layers.append(nn.Linear(input_dim, hidden_dim))
            else:
                self.shared_layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Actor head (policy)
        if action_type == "discrete":
            self.actor = nn.Linear(hidden_dim, action_dim)
        elif action_type == "multi_binary" and multi_binary:
            self.actor = nn.Linear(hidden_dim, n_buttons)
        else:
            raise ValueError(f"Unsupported action type: {action_type}")
        
        # Critic head (value function)
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0)
    
    def _get_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply activation function."""
        if self.activation.lower() == "relu":
            return F.relu(x)
        elif self.activation.lower() == "tanh":
            return torch.tanh(x)
        elif self.activation.lower() == "elu":
            return F.elu(x)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
    
    def _forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through shared layers."""
        for layer in self.shared_layers:
            x = self._get_activation(layer(x))
        return x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through actor-critic network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Tuple of (action_logits, value)
        """
        shared_features = self._forward_shared(x)
        
        # Actor head
        action_logits = self.actor(shared_features)
        
        # Critic head
        value = self.critic(shared_features)
        
        return action_logits, value
    
    def act(
        self, 
        latent: torch.Tensor, 
        deterministic: bool = False
    ) -> Tuple[Union[int, np.ndarray], Dict[str, Any]]:
        """Sample action from policy.
        
        Args:
            latent: Current latent state
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Tuple of (action, info_dict)
        """
        action_logits, value = self.forward(latent)
        
        if self.action_type == "discrete":
            if deterministic:
                action = torch.argmax(action_logits, dim=-1)
            else:
                # Create categorical distribution
                action_probs = F.softmax(action_logits, dim=-1)
                action_dist = dist.Categorical(action_probs)
                action = action_dist.sample()
            
            action = action.item() if action.dim() == 0 else action.cpu().numpy().item()
            
        elif self.action_type == "multi_binary" and self.multi_binary:
            if deterministic:
                action = (action_logits > 0).float()
            else:
                # Create Bernoulli distributions for each button
                action_probs = torch.sigmoid(action_logits)
                action_dist = dist.Bernoulli(action_probs)
                action = action_dist.sample()
            
            action = action.cpu().numpy()
        
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")
        
        info = {
            "value": value.detach().item() if value.dim() == 0 else value.detach().cpu().numpy(),
            "action_logits": action_logits.detach().cpu().numpy()
        }
        
        return action, info
    
    def log_prob(self, latent: torch.Tensor, action: Union[int, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Get log probability of action under policy.
        
        Args:
            latent: Current latent state
            action: Action taken
            
        Returns:
            Log probability tensor
        """
        action_logits, _ = self.forward(latent)
        
        if self.action_type == "discrete":
            # Convert action to tensor if needed
            if isinstance(action, (int, np.integer)):
                action = torch.tensor(action, device=latent.device)
            elif isinstance(action, np.ndarray):
                action = torch.from_numpy(action).to(latent.device)
            
            action_probs = F.softmax(action_logits, dim=-1)
            action_dist = dist.Categorical(action_probs)
            return action_dist.log_prob(action)
        
        elif self.action_type == "multi_binary" and self.multi_binary:
            # Convert action to tensor if needed
            if isinstance(action, np.ndarray):
                action = torch.from_numpy(action).to(latent.device)
            
            # Ensure action is float32 for Bernoulli distribution
            action = action.float()
            
            action_probs = torch.sigmoid(action_logits)
            action_dist = dist.Bernoulli(action_probs)
            return action_dist.log_prob(action).sum(dim=-1)
        
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")
    
    def value(self, latent: torch.Tensor) -> torch.Tensor:
        """Get value estimate for latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Value estimate
        """
        _, value = self.forward(latent)
        return value.squeeze(-1)
    
    def entropy(self, latent: torch.Tensor) -> torch.Tensor:
        """Get policy entropy for latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Policy entropy
        """
        action_logits, _ = self.forward(latent)
        
        if self.action_type == "discrete":
            action_probs = F.softmax(action_logits, dim=-1)
            action_dist = dist.Categorical(action_probs)
            return action_dist.entropy()
        
        elif self.action_type == "multi_binary" and self.multi_binary:
            action_probs = torch.sigmoid(action_logits)
            action_dist = dist.Bernoulli(action_probs)
            return action_dist.entropy().sum(dim=-1)
        
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")
    
    def get_action_probs(self, latent: torch.Tensor) -> torch.Tensor:
        """Get action probabilities for latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Action probabilities
        """
        action_logits, _ = self.forward(latent)
        
        if self.action_type == "discrete":
            return F.softmax(action_logits, dim=-1)
        elif self.action_type == "multi_binary" and self.multi_binary:
            return torch.sigmoid(action_logits)
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")


class APPOActorCritic(ActorCriticPolicy):
    """APPO-style actor-critic with additional features."""
    
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = "relu",
        action_type: str = "discrete",
        multi_binary: bool = False,
        n_buttons: int = 0,
        use_layer_norm: bool = True,
        use_feature_norm: bool = True
    ):
        super().__init__(
            input_dim=input_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            action_type=action_type,
            multi_binary=multi_binary,
            n_buttons=n_buttons
        )
        
        self.use_layer_norm = use_layer_norm
        self.use_feature_norm = use_feature_norm
        
        # Layer normalization
        if use_layer_norm:
            self.layer_norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(num_layers)
            ])
        
        # Feature normalization
        if use_feature_norm:
            self.feature_norm = nn.LayerNorm(input_dim)
    
    def _forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through shared layers with normalization."""
        if self.use_feature_norm:
            x = self.feature_norm(x)
        
        for i, layer in enumerate(self.shared_layers):
            x = layer(x)
            if self.use_layer_norm:
                x = self.layer_norms[i](x)
            x = self._get_activation(x)
        
        return x
    
    def get_kl_divergence(self, old_latent: torch.Tensor, new_latent: torch.Tensor) -> torch.Tensor:
        """Compute KL divergence between old and new policies.
        
        Args:
            old_latent: Latent from old policy
            new_latent: Latent from new policy
            
        Returns:
            KL divergence
        """
        old_logits, _ = self.forward(old_latent)
        new_logits, _ = self.forward(new_latent)
        
        if self.action_type == "discrete":
            old_probs = F.softmax(old_logits, dim=-1)
            new_probs = F.softmax(new_logits, dim=-1)
            
            # KL divergence: sum(p * log(p/q))
            kl_div = (old_probs * (torch.log(old_probs + 1e-8) - torch.log(new_probs + 1e-8))).sum(dim=-1)
        
        elif self.action_type == "multi_binary" and self.multi_binary:
            old_probs = torch.sigmoid(old_logits)
            new_probs = torch.sigmoid(new_logits)
            
            # KL divergence for Bernoulli distributions
            kl_div = (old_probs * torch.log(old_probs / (new_probs + 1e-8)) + 
                     (1 - old_probs) * torch.log((1 - old_probs) / (1 - new_probs + 1e-8))).sum(dim=-1)
        
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")
        
        return kl_div

"""Vector encoder for state-based observations."""

import logging
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavejepa.config.schemas import PerceptionConfig, GridConfig
from wavejepa.domain.interfaces import Encoder
from wavejepa.domain.types import Observation, LatentGrid


logger = logging.getLogger(__name__)


class VectorEncoder(nn.Module, Encoder):
    """Encoder for vector-based observations (e.g., CartPole state)."""

    def __init__(
        self,
        perception_config: PerceptionConfig,
        grid_config: GridConfig,
        device: str = "cpu",
    ) -> None:
        """Initialize vector encoder.
        
        Args:
            perception_config: Perception configuration
            grid_config: Target latent grid configuration
            device: Device for computations
        """
        super().__init__()
        
        self.perception_config = perception_config
        self.grid_config = grid_config
        self.device = device
        
        # Input dimension
        self.input_dim = perception_config.input_dim
        if self.input_dim is None:
            raise ValueError("input_dim must be specified for vector encoder")
        
        # Output dimensions
        self.output_channels = grid_config.channels
        self.output_height = grid_config.height
        self.output_width = grid_config.width
        self.output_dim = self.output_channels * self.output_height * self.output_width
        
        # Build network
        self.hidden_dims = perception_config.hidden_dims
        self.activation = self._get_activation(perception_config.activation)
        self.dropout = nn.Dropout(perception_config.dropout)
        
        self.network = self._build_network()
        
        # Move to device
        self.to(device)
        
        logger.info(
            f"VectorEncoder initialized: {self.input_dim} -> "
            f"({self.output_channels}, {self.output_height}, {self.output_width})"
        )

    def _get_activation(self, activation_name: str) -> nn.Module:
        """Get activation function by name.
        
        Args:
            activation_name: Name of activation function
            
        Returns:
            Activation function module
        """
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "leaky_relu": nn.LeakyReLU(),
            "swish": nn.SiLU(),
        }
        
        if activation_name not in activations:
            logger.warning(f"Unknown activation {activation_name}, using ReLU")
            return nn.ReLU()
        
        return activations[activation_name]

    def _build_network(self) -> nn.Module:
        """Build the encoder network.
        
        Returns:
            Sequential network module
        """
        layers = []
        
        # Input layer
        prev_dim = self.input_dim
        
        # Hidden layers
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self.activation,
                self.dropout,
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        
        return nn.Sequential(*layers)

    def encode(self, observation: Observation) -> LatentGrid:
        """Encode observation to latent grid.
        
        Args:
            observation: Vector observation
            
        Returns:
            Latent grid representation
        """
        # Convert to tensor if needed
        if isinstance(observation, torch.Tensor):
            obs_tensor = observation.to(self.device)
        else:
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        # Ensure correct shape
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)  # Add batch dimension
        
        # Forward pass
        with torch.no_grad():
            latent_flat = self.network(obs_tensor)
            
            # Reshape to grid format
            batch_size = latent_flat.shape[0]
            latent_grid = latent_flat.view(
                batch_size, 
                self.output_channels, 
                self.output_height, 
                self.output_width
            )
            
            # Remove batch dimension if single observation
            if batch_size == 1:
                latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)

    def forward(self, observation: Observation) -> LatentGrid:
        """Forward pass with gradients (for training).
        
        Args:
            observation: Vector observation
            
        Returns:
            Latent grid representation
        """
        # Convert to tensor if needed
        if isinstance(observation, torch.Tensor):
            # Preserve the original tensor's device
            obs_tensor = observation
        else:
            # Convert other types to tensor on the encoder's device
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        # Ensure correct shape
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)  # Add batch dimension
        
        # Forward pass
        latent_flat = self.network(obs_tensor)
        
        # Reshape to grid format
        batch_size = latent_flat.shape[0]
        latent_grid = latent_flat.view(
            batch_size, 
            self.output_channels, 
            self.output_height, 
            self.output_width
        )
        
        # Remove batch dimension if single observation
        if batch_size == 1:
            latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get output latent grid shape."""
        return (self.output_channels, self.output_height, self.output_width)

    def get_num_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LinearVectorEncoder(VectorEncoder):
    """Simple linear encoder for vector observations."""

    def _build_network(self) -> nn.Module:
        """Build simple linear network.
        
        Returns:
            Linear network module
        """
        return nn.Sequential(
            nn.Linear(self.input_dim, self.output_dim),
            self.activation,
        )


class MLPVectorEncoder(VectorEncoder):
    """Multi-layer perceptron encoder for vector observations."""

    def __init__(
        self,
        perception_config: PerceptionConfig,
        grid_config: GridConfig,
        device: str = "cpu",
        use_batch_norm: bool = False,
        use_residual: bool = False,
    ) -> None:
        """Initialize MLP vector encoder.
        
        Args:
            perception_config: Perception configuration
            grid_config: Target latent grid configuration
            device: Device for computations
            use_batch_norm: Whether to use batch normalization
            use_residual: Whether to use residual connections
        """
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual
        
        super().__init__(perception_config, grid_config, device)

    def _build_network(self) -> nn.Module:
        """Build MLP network with optional batch norm and residual connections.
        
        Returns:
            MLP network module
        """
        layers = []
        
        # Input layer
        prev_dim = self.input_dim
        
        # Hidden layers
        for i, hidden_dim in enumerate(self.hidden_dims):
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Batch normalization
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            layers.append(self.activation)
            
            # Dropout
            if self.perception_config.dropout > 0:
                layers.append(self.dropout)
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        
        if self.use_residual and len(self.hidden_dims) > 0:
            return ResidualMLP(layers, self.input_dim, self.output_dim)
        else:
            return nn.Sequential(*layers)


class ResidualMLP(nn.Module):
    """MLP with residual connections."""

    def __init__(
        self, 
        layers: List[nn.Module], 
        input_dim: int, 
        output_dim: int
    ) -> None:
        """Initialize residual MLP.
        
        Args:
            layers: List of layers
            input_dim: Input dimension
            output_dim: Output dimension
        """
        super().__init__()
        
        self.layers = nn.ModuleList(layers)
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Projection for residual connection if dimensions don't match
        if input_dim != output_dim:
            self.input_projection = nn.Linear(input_dim, output_dim)
        else:
            self.input_projection = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        residual = self.input_projection(x)
        
        # Pass through layers
        for layer in self.layers:
            x = layer(x)
        
        # Add residual connection
        return x + residual


def create_vector_encoder(
    perception_config: PerceptionConfig,
    grid_config: GridConfig,
    device: str = "cpu",
    encoder_type: str = "mlp",
) -> VectorEncoder:
    """Factory function to create vector encoders.
    
    Args:
        perception_config: Perception configuration
        grid_config: Grid configuration
        device: Device for computations
        encoder_type: Type of encoder ("linear", "mlp", "residual")
        
    Returns:
        Created vector encoder
        
    Raises:
        ValueError: If encoder_type is not supported
    """
    if encoder_type == "linear":
        return LinearVectorEncoder(perception_config, grid_config, device)
    elif encoder_type == "mlp":
        return MLPVectorEncoder(perception_config, grid_config, device)
    elif encoder_type == "residual":
        return MLPVectorEncoder(
            perception_config, grid_config, device, 
            use_batch_norm=True, use_residual=True
        )
    else:
        raise ValueError(f"Unknown vector encoder type: {encoder_type}")

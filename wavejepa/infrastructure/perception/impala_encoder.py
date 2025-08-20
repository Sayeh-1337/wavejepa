"""IMPALA CNN encoder for pixel-based observations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ImpalaBlock(nn.Module):
    """IMPALA residual block with max pooling."""
    
    def __init__(self, in_channels: int, out_channels: int, pool_size: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pool_size = pool_size
        
        # First conv layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second conv layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = None
        
        # Max pooling
        self.pool = nn.MaxPool2d(pool_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through IMPALA block."""
        residual = x
        
        # First conv + bn + relu
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Second conv + bn
        x = self.bn2(self.conv2(x))
        
        # Residual connection
        if self.residual_conv is not None:
            residual = self.residual_conv(residual)
        x = F.relu(x + residual)
        
        # Max pooling
        x = self.pool(x)
        
        return x


class ImpalaEncoder(nn.Module):
    """IMPALA CNN encoder for pixel observations."""
    
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 16,
        latent_dim: int = 256,
        input_height: int = 72,
        input_width: int = 128
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        self.input_height = input_height
        self.input_width = input_width
        
        # IMPALA blocks
        self.block1 = ImpalaBlock(in_channels, base_channels)
        self.block2 = ImpalaBlock(base_channels, base_channels * 2)
        self.block3 = ImpalaBlock(base_channels * 2, base_channels * 2)
        
        # Calculate flattened size after convolutions
        # Each block reduces spatial dimensions by pool_size=2
        conv_height = input_height // 8  # 3 blocks with pool_size=2
        conv_width = input_width // 8
        conv_channels = base_channels * 2
        
        self.flatten_size = conv_height * conv_width * conv_channels
        
        # Final linear layer
        self.fc = nn.Linear(self.flatten_size, latent_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through IMPALA encoder.
        
        Args:
            x: Input tensor of shape (batch_size, in_channels, height, width)
               or (batch_size, in_channels, height, width) for single sample
               
        Returns:
            Encoded tensor of shape (batch_size, latent_dim)
        """
        # Ensure input is in channels_first format
        if x.dim() == 3:
            x = x.unsqueeze(0)  # Add batch dimension
        
        # Normalize input to [0, 1] if not already
        if x.max() > 1.0:
            x = x / 255.0
        
        # IMPALA blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Final linear layer
        x = F.relu(self.fc(x))
        
        return x
    
    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent representation.
        
        Args:
            observation: Input observation tensor
            
        Returns:
            Latent representation
        """
        return self.forward(observation)
    
    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get the output latent shape (C, H, W) for compatibility."""
        # For compatibility with existing interfaces, return a 3D shape
        # In practice, this encoder outputs 1D latent vectors
        return (self.latent_dim, 1, 1)
    
    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Get intermediate feature maps for visualization.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature maps from the last conv layer
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        
        if x.max() > 1.0:
            x = x / 255.0
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        return x


class ImpalaEncoderWithRNN(nn.Module):
    """IMPALA encoder with optional RNN core."""
    
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 16,
        latent_dim: int = 256,
        rnn_hidden_size: int = 256,
        use_rnn: bool = True,
        rnn_type: str = "lstm",
        input_height: int = 72,
        input_width: int = 128
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        self.rnn_hidden_size = rnn_hidden_size
        self.use_rnn = use_rnn
        self.rnn_type = rnn_type
        self.input_height = input_height
        self.input_width = input_width
        
        # IMPALA encoder
        self.encoder = ImpalaEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_dim=latent_dim,
            input_height=input_height,
            input_width=input_width
        )
        
        # RNN core
        if use_rnn:
            if rnn_type.lower() == "lstm":
                self.rnn = nn.LSTM(latent_dim, rnn_hidden_size, batch_first=True)
            elif rnn_type.lower() == "gru":
                self.rnn = nn.GRU(latent_dim, rnn_hidden_size, batch_first=True)
            else:
                raise ValueError(f"Unsupported RNN type: {rnn_type}")
            
            # Projection from RNN output to latent
            self.rnn_proj = nn.Linear(rnn_hidden_size, latent_dim)
        else:
            self.rnn = None
            self.rnn_proj = None
    
    def forward(
        self, 
        x: torch.Tensor, 
        hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through encoder and RNN.
        
        Args:
            x: Input tensor of shape (batch_size, in_channels, height, width)
            hidden_state: Previous hidden state (optional)
            
        Returns:
            Tuple of (processed_latent, new_hidden_state)
        """
        # Encode observation
        latent = self.encoder(x)
        
        if self.use_rnn and self.rnn is not None:
            # Reshape for RNN: (batch_size, 1, latent_dim)
            latent = latent.unsqueeze(1)
            
            # RNN forward pass
            if hidden_state is None:
                rnn_out, new_hidden = self.rnn(latent)
            else:
                rnn_out, new_hidden = self.rnn(latent, hidden_state)
            
            # Project back to latent dimension
            processed_latent = self.rnn_proj(rnn_out.squeeze(1))
            
            return processed_latent, new_hidden
        else:
            # No RNN, return latent as-is
            return latent, hidden_state
    
    def reset_hidden(self, batch_size: int) -> torch.Tensor:
        """Reset hidden state for new episode.
        
        Args:
            batch_size: Batch size for hidden state
            
        Returns:
            Initial hidden state
        """
        if not self.use_rnn or self.rnn is None:
            return torch.zeros(1, batch_size, self.rnn_hidden_size)
        
        if self.rnn_type.lower() == "lstm":
            # LSTM has both hidden and cell state
            return (
                torch.zeros(1, batch_size, self.rnn_hidden_size),
                torch.zeros(1, batch_size, self.rnn_hidden_size)
            )
        else:
            # GRU has only hidden state
            return torch.zeros(1, batch_size, self.rnn_hidden_size)
    
    @property
    def hidden_size(self) -> int:
        """Get hidden state size."""
        return self.rnn_hidden_size if self.use_rnn else 0
    
    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent representation (without RNN)."""
        return self.encoder(observation)

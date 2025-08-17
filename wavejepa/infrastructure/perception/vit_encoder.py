"""Vision Transformer encoder for image observations."""

import logging
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavejepa.config.schemas import PerceptionConfig, GridConfig
from wavejepa.domain.interfaces import Encoder
from wavejepa.domain.types import Observation, LatentGrid


logger = logging.getLogger(__name__)


class PatchEmbedding(nn.Module):
    """2D patch embedding layer for ViT."""
    
    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 16,
        in_channels: int = 4,
        embed_dim: int = 256,
    ) -> None:
        """Initialize patch embedding.
        
        Args:
            img_size: Input image size (assumes square)
            patch_size: Size of each patch
            in_channels: Number of input channels (e.g., 4 for stacked frames)
            embed_dim: Embedding dimension
        """
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        # Calculate number of patches
        self.num_patches_h = img_size // patch_size
        self.num_patches_w = img_size // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # Patch projection using convolution
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Patch embeddings of shape (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"Input size {H}x{W} doesn't match expected {self.img_size}x{self.img_size}"
        assert C == self.in_channels, \
            f"Input channels {C} doesn't match expected {self.in_channels}"
        
        # Project patches: (B, C, H, W) -> (B, embed_dim, H//patch_size, W//patch_size)
        x = self.projection(x)
        
        # Flatten spatial dimensions: (B, embed_dim, Hp, Wp) -> (B, embed_dim, num_patches)
        B, D, Hp, Wp = x.shape
        x = x.flatten(2)
        
        # Transpose: (B, embed_dim, num_patches) -> (B, num_patches, embed_dim)
        x = x.transpose(1, 2)
        
        return x


class PositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding for ViT."""
    
    def __init__(self, embed_dim: int, max_len: int = 256) -> None:
        """Initialize 2D positional encoding.
        
        Args:
            embed_dim: Embedding dimension
            max_len: Maximum sequence length (should be >= num_patches)
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_len = max_len
        
        # Create 2D positional encoding
        pe = torch.zeros(max_len, embed_dim)
        
        # Use standard sinusoidal encoding for simplicity
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * 
                           (-math.log(10000.0) / embed_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, embed_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (B, num_patches, embed_dim)
            
        Returns:
            Tensor with positional encoding added
        """
        B, num_patches, embed_dim = x.shape
        assert num_patches <= self.max_len, \
            f"Number of patches {num_patches} exceeds max length {self.max_len}"
        
        # Add positional encoding
        x = x + self.pe[:, :num_patches, :embed_dim]
        
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention module."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        """Initialize multi-head attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections for Q, K, V
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (B, N, embed_dim)
            
        Returns:
            Output tensor of shape (B, N, embed_dim)
        """
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        """Initialize transformer block.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            mlp_ratio: Ratio of MLP hidden dimension to embedding dimension
            dropout: Dropout rate
        """
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections.
        
        Args:
            x: Input tensor of shape (B, N, embed_dim)
            
        Returns:
            Output tensor of shape (B, N, embed_dim)
        """
        # Self-attention with residual
        x = x + self.attn(self.norm1(x))
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        return x


class ViTGridProjector(nn.Module):
    """Projects ViT embeddings to grid format for CA compatibility."""
    
    def __init__(self, embed_dim: int, out_channels: int) -> None:
        """Initialize grid projector.
        
        Args:
            embed_dim: Input embedding dimension from ViT
            out_channels: Output channels for CA grid
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.out_channels = out_channels
        
        # 1x1 convolution for channel projection
        self.proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1, bias=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ViT output to grid format.
        
        Args:
            x: ViT output tensor of shape (B, embed_dim, H, W)
            
        Returns:
            Grid tensor of shape (B, out_channels, H, W)
        """
        return self.proj(x)


class ViTEncoder(nn.Module, Encoder):
    """Vision Transformer encoder for stacked grayscale frames."""
    
    def __init__(
        self,
        in_channels: int = 4,
        img_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        out_channels: int = 64,
        device: str = "cpu",
    ) -> None:
        """Initialize ViT encoder.
        
        Args:
            in_channels: Number of input channels (stacked frames)
            img_size: Input image size (square)
            patch_size: Size of each patch
            embed_dim: Embedding dimension
            depth: Number of transformer layers
            num_heads: Number of attention heads
            mlp_ratio: MLP expansion ratio
            dropout: Dropout rate
            out_channels: Output channels for CA grid
            device: Device for computation
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.out_channels = out_channels
        self.device = device
        
        # Calculate output grid dimensions
        self.grid_h = img_size // patch_size
        self.grid_w = img_size // patch_size
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(
            embed_dim=embed_dim,
            max_len=self.patch_embed.num_patches
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(depth)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Grid projector for CA compatibility
        self.grid_projector = ViTGridProjector(embed_dim, out_channels)
        
        # Initialize weights for reproducibility
        self._init_weights()
        
        # Move to device
        self.to(device)
        
        logger.info(
            f"ViTEncoder initialized: "
            f"({in_channels}, {img_size}, {img_size}) -> "
            f"({out_channels}, {self.grid_h}, {self.grid_w}), "
            f"embed_dim={embed_dim}, depth={depth}, heads={num_heads}"
        )
    
    def _init_weights(self) -> None:
        """Initialize weights for reproducibility."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                # Kaiming normal initialization for conv layers
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # Standard initialization for layer norm
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ViT encoder.
        
        Args:
            x: Input tensor of shape (B, in_channels, img_size, img_size)
            
        Returns:
            Grid tensor of shape (B, out_channels, grid_h, grid_w)
        """
        B = x.shape[0]
        
        # Patch embedding: (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.patch_embed(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.norm(x)
        
        # Reshape to grid format: (B, num_patches, embed_dim) -> (B, embed_dim, grid_h, grid_w)
        x = x.transpose(1, 2).reshape(B, self.embed_dim, self.grid_h, self.grid_w)
        
        # Project to target channels
        x = self.grid_projector(x)
        
        return x
    
    def encode(self, observation: Observation) -> LatentGrid:
        """Encode observation to latent grid (inference mode)."""
        if isinstance(observation, torch.Tensor):
            # Preserve the original tensor's device
            obs_tensor = observation
        else:
            # Convert other types to tensor on the encoder's device
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        if obs_tensor.dim() == 3:
            obs_tensor = obs_tensor.unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            latent_grid = self.forward(obs_tensor)
            
            if latent_grid.shape[0] == 1:
                latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)
    
    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return (self.out_channels, self.grid_h, self.grid_w)


def create_vit_encoder(
    perception_config: PerceptionConfig,
    grid_config: GridConfig,
    device: str = "cpu",
) -> ViTEncoder:
    """Factory function to create ViT encoder from configs.
    
    Args:
        perception_config: Perception configuration
        grid_config: Grid configuration
        device: Device for computation
        
    Returns:
        Configured ViT encoder
    """
    return ViTEncoder(
        in_channels=perception_config.input_channels or 4,
        img_size=perception_config.input_height or 128,
        patch_size=perception_config.patch_size,
        embed_dim=getattr(perception_config, 'vit_dim', 256),
        depth=getattr(perception_config, 'vit_depth', 6),
        num_heads=getattr(perception_config, 'vit_heads', 8),
        out_channels=grid_config.channels,
        device=device
    )

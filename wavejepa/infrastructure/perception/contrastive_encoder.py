"""Contrastive learning encoder for self-supervised representation learning."""

import logging
from typing import Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import copy

from wavejepa.config.schemas import PerceptionConfig, GridConfig
from wavejepa.domain.interfaces import Encoder
from wavejepa.domain.types import Observation, LatentGrid


logger = logging.getLogger(__name__)


class ContrastiveEncoder(nn.Module, Encoder):
    """Contrastive learning encoder with self-supervised pretraining."""
    
    def __init__(
        self,
        perception_config: PerceptionConfig,
        grid_config: GridConfig,
        device: str = "cpu",
        temperature: float = 0.1,
        queue_size: int = 65536,
    ):
        super().__init__()
        
        self.perception_config = perception_config
        self.grid_config = grid_config
        self.device = device
        self.temperature = temperature
        
        # Input dimensions
        self.input_channels = perception_config.input_channels or 4
        self.input_height = perception_config.input_height or 160
        self.input_width = perception_config.input_width or 160
        
        # Output dimensions
        self.output_channels = grid_config.channels
        self.output_height = grid_config.height
        self.output_width = grid_config.width
        
        # Build encoder network
        self.encoder = self._build_encoder()
        self.projection_head = self._build_projection_head()
        
        # Momentum encoder (for contrastive learning)
        self.momentum_encoder = copy.deepcopy(self.encoder)
        self.momentum_projection = copy.deepcopy(self.projection_head)
        
        # Freeze momentum encoder
        for param in self.momentum_encoder.parameters():
            param.requires_grad = False
        for param in self.momentum_projection.parameters():
            param.requires_grad = False
        
        # Queue for contrastive learning
        self.queue_size = queue_size
        self.register_buffer("queue", torch.randn(128, queue_size))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        
        # Data augmentations
        self.augmentations = T.Compose([
            T.RandomResizedCrop(self.input_height, scale=(0.2, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ])
        
        self.to(device)
        logger.info(f"ContrastiveEncoder initialized with temperature={temperature}")
    
    def _build_encoder(self) -> nn.Module:
        """Build the main encoder network."""
        layers = []
        in_channels = self.input_channels
        
        # Enhanced conv architecture
        conv_configs = [
            (64, 3, 2),   # 64 channels, kernel 3, stride 2
            (128, 3, 2),  # 128 channels, kernel 3, stride 2
            (256, 3, 2),  # 256 channels, kernel 3, stride 2
            (512, 3, 1),  # 512 channels, kernel 3, stride 1
        ]
        
        for out_channels, kernel_size, stride in conv_configs:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        
        return nn.Sequential(*layers)
    
    def _build_projection_head(self) -> nn.Module:
        """Build projection head for contrastive learning."""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 128),  # Projection dimension
        )
    
    def encode(self, observation: Observation) -> LatentGrid:
        """Encode observation to latent grid."""
        if isinstance(observation, torch.Tensor):
            obs_tensor = observation.to(self.device)
        else:
            obs_tensor = torch.tensor(observation, device=self.device, dtype=torch.float32)
        
        # Handle different input formats
        if obs_tensor.dim() == 2:
            # Single grayscale image: (H, W) -> (1, 1, H, W)
            obs_tensor = obs_tensor.unsqueeze(0).unsqueeze(0)
        elif obs_tensor.dim() == 3:
            # Single RGB image: (C, H, W) -> (1, C, H, W)
            obs_tensor = obs_tensor.unsqueeze(0)
        elif obs_tensor.dim() == 4:
            # Batch of images: (B, C, H, W) - already correct
            pass
        else:
            raise ValueError(f"Unexpected observation shape: {obs_tensor.shape}")
        
        # Ensure we have the right number of channels
        if obs_tensor.shape[1] != self.input_channels:
            if obs_tensor.shape[1] == 1 and self.input_channels == 4:
                # Convert grayscale to 4-channel by repeating
                obs_tensor = obs_tensor.repeat(1, 4, 1, 1)
            elif obs_tensor.shape[1] == 3 and self.input_channels == 4:
                # Convert RGB to 4-channel by adding a channel
                obs_tensor = torch.cat([obs_tensor, obs_tensor[:, :1]], dim=1)
            else:
                raise ValueError(f"Cannot convert {obs_tensor.shape[1]} channels to {self.input_channels} channels")
        
        with torch.no_grad():
            features = self.encoder(obs_tensor)
            # Resize to target grid size
            latent_grid = F.interpolate(
                features, 
                size=(self.output_height, self.output_width),
                mode='bilinear',
                align_corners=False
            )
            
            # Project to target channels
            if latent_grid.shape[1] != self.output_channels:
                latent_grid = F.conv2d(
                    latent_grid, 
                    torch.randn(self.output_channels, latent_grid.shape[1], 1, 1, device=self.device),
                    bias=None
                )
            
            if latent_grid.shape[0] == 1:
                latent_grid = latent_grid.squeeze(0)
        
        return LatentGrid(latent_grid)
    
    def forward(self, observation: Observation) -> LatentGrid:
        """Forward pass with gradients."""
        return self.encode(observation)
    
    def contrastive_loss(self, obs_batch: torch.Tensor) -> torch.Tensor:
        """Compute contrastive learning loss."""
        batch_size = obs_batch.shape[0]
        
        # Create two augmented views
        obs_aug1 = torch.stack([self.augmentations(obs) for obs in obs_batch])
        obs_aug2 = torch.stack([self.augmentations(obs) for obs in obs_batch])
        
        # Encode views
        z1 = self.projection_head(self.encoder(obs_aug1))  # (B, 128)
        z2 = self.projection_head(self.encoder(obs_aug2))  # (B, 128)
        
        # Normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Get momentum features
        with torch.no_grad():
            self._update_momentum_encoder()
            k1 = self.momentum_projection(self.momentum_encoder(obs_aug1))
            k2 = self.momentum_projection(self.momentum_encoder(obs_aug2))
            k1 = F.normalize(k1, dim=1)
            k2 = F.normalize(k2, dim=1)
        
        # Compute logits
        logits_11 = torch.mm(z1, k1.T) / self.temperature
        logits_12 = torch.mm(z1, k2.T) / self.temperature
        logits_21 = torch.mm(z2, k1.T) / self.temperature
        logits_22 = torch.mm(z2, k2.T) / self.temperature
        
        # Positive pairs
        logits_11_pos = torch.diag(logits_11)
        logits_12_pos = torch.diag(logits_12)
        logits_21_pos = torch.diag(logits_21)
        logits_22_pos = torch.diag(logits_22)
        
        # Negative pairs
        logits_11_neg = logits_11[torch.eye(batch_size).bool() == False].view(batch_size, -1)
        logits_12_neg = logits_12[torch.eye(batch_size).bool() == False].view(batch_size, -1)
        logits_21_neg = logits_21[torch.eye(batch_size).bool() == False].view(batch_size, -1)
        logits_22_neg = logits_22[torch.eye(batch_size).bool() == False].view(batch_size, -1)
        
        # InfoNCE loss
        loss_11 = -torch.log(
            torch.exp(logits_11_pos) / 
            (torch.exp(logits_11_pos) + torch.exp(logits_11_neg).sum(dim=1))
        ).mean()
        
        loss_12 = -torch.log(
            torch.exp(logits_12_pos) / 
            (torch.exp(logits_12_pos) + torch.exp(logits_12_neg).sum(dim=1))
        ).mean()
        
        loss_21 = -torch.log(
            torch.exp(logits_21_pos) / 
            (torch.exp(logits_21_pos) + torch.exp(logits_21_neg).sum(dim=1))
        ).mean()
        
        loss_22 = -torch.log(
            torch.exp(logits_22_pos) / 
            (torch.exp(logits_22_pos) + torch.exp(logits_22_neg).sum(dim=1))
        ).mean()
        
        total_loss = (loss_11 + loss_12 + loss_21 + loss_22) / 4
        return total_loss
    
    def _update_momentum_encoder(self, momentum: float = 0.999) -> None:
        """Update momentum encoder."""
        for param_q, param_k in zip(self.encoder.parameters(), self.momentum_encoder.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1 - momentum)
        
        for param_q, param_k in zip(self.projection_head.parameters(), self.momentum_projection.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1 - momentum)
    
    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return (self.output_channels, self.output_height, self.output_width)

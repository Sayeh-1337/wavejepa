"""Adapters for different input modalities."""

import logging
from collections import deque
from typing import Deque, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class MultiActionEmbed(nn.Module):
    """Multi-action embedding for multi-binary action spaces."""
    
    def __init__(self, n_buttons: int, C: int, H: int, W: int):
        super().__init__()
        self.n_buttons = n_buttons
        self.C = C
        self.H = H
        self.W = W
        self.E = nn.Parameter(torch.randn(n_buttons, C))
        
    def forward(self, a_multi: torch.Tensor) -> torch.Tensor:
        """
        Args:
            a_multi: Multi-hot action tensor of shape (N, n_buttons) with 0/1 values
            
        Returns:
            Action embedding of shape (N, C, H, W)
        """
        # Compute weighted sum of button embeddings
        v = a_multi @ self.E  # (N, C)
        # Expand to spatial dimensions
        return v.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.H, self.W)


class EnemyMonitor(nn.Module):
    """Tiny monitor for enemy detection from latent representations."""
    
    def __init__(self, C: int, device: str = "cpu"):
        super().__init__()
        self.C = C
        self.device = device
        
        # Simple pooling + MLP to detect enemies
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(C, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent representation of shape (B, C, H, W)
            
        Returns:
            Enemy logit of shape (B, 1) in range [0, 1]
        """
        # Global average pooling
        pooled = self.pool(z).squeeze(-1).squeeze(-1)  # (B, C)
        
        # MLP to get enemy probability
        enemy_logit = self.mlp(pooled)  # (B, 1)
        
        return enemy_logit


class VisionAdapter:
    """Adapter for vision/image inputs with frame stacking and preprocessing."""

    def __init__(
        self,
        img_size: int = 128,
        stack: int = 4,
        keep_grayscale: bool = True,
        device: str = "cpu",
    ) -> None:
        """Initialize vision adapter.
        
        Args:
            img_size: Target image size (square images)
            stack: Number of frames to stack
            keep_grayscale: Whether to keep inputs as grayscale
            device: Torch device for processing
        """
        self.img_size = img_size
        self.stack = stack
        self.keep_grayscale = keep_grayscale
        self.device = device
        
        # Frame buffer for stacking
        self.frame_buffer: Deque[np.ndarray] = deque(maxlen=stack)
        self.last_frame_delta = 0.0
        
        logger.info(
            f"VisionAdapter initialized: img_size={img_size}, "
            f"stack={stack}, grayscale={keep_grayscale}, device={device}"
        )

    def reset(self, initial_frame: np.ndarray) -> torch.Tensor:
        """Reset adapter with initial frame.
        
        Args:
            initial_frame: Initial frame from environment
            
        Returns:
            Stacked frames tensor of shape (1, K, H, W) in range [0, 1]
        """
        # Process initial frame
        processed_frame = self._preprocess_frame(initial_frame)
        
        # Fill buffer with initial frame
        self.frame_buffer.clear()
        for _ in range(self.stack):
            self.frame_buffer.append(processed_frame)
        
        # Stack frames and convert to tensor
        stacked_tensor = self._stack_frames()
        
        # Reset frame delta
        self.last_frame_delta = 0.0
        
        logger.debug(f"VisionAdapter reset with frame shape: {initial_frame.shape}")
        
        return stacked_tensor

    def append(self, frame: np.ndarray) -> torch.Tensor:
        """Append new frame and return stacked frames.
        
        Args:
            frame: New frame from environment
            
        Returns:
            Stacked frames tensor of shape (1, K, H, W) in range [0, 1]
        """
        # Process new frame
        processed_frame = self._preprocess_frame(frame)
        
        # Calculate frame delta if we have previous frames
        if len(self.frame_buffer) > 0:
            previous_frame = self.frame_buffer[-1]
            self.last_frame_delta = self._calculate_frame_delta(
                processed_frame, previous_frame
            )
        else:
            self.last_frame_delta = 0.0
        
        # Add to buffer (automatically removes oldest if full)
        self.frame_buffer.append(processed_frame)
        
        # Stack frames and convert to tensor
        stacked_tensor = self._stack_frames()
        
        return stacked_tensor

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess a single frame.
        
        Args:
            frame: Raw frame from environment
            
        Returns:
            Preprocessed frame as uint8 numpy array
        """
        # Ensure frame is numpy array
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        
        frame = np.array(frame, dtype=np.uint8)
        
        # Handle different input shapes
        if frame.ndim == 3:
            if self.keep_grayscale:
                # Convert RGB to grayscale
                if frame.shape[2] == 3:
                    frame = np.mean(frame, axis=2).astype(np.uint8)
                elif frame.shape[2] == 1:
                    frame = frame.squeeze(2)
                # If already single channel, keep as is
        elif frame.ndim == 2:
            # Already grayscale, keep as is
            pass
        else:
            raise ValueError(f"Unexpected frame shape: {frame.shape}")
        
        # Ensure frame is 2D for processing
        if frame.ndim != 2:
            raise ValueError(f"Frame should be 2D after preprocessing, got shape: {frame.shape}")
        
        # Resize using torch for better performance
        # Convert to tensor for resizing
        frame_tensor = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        
        # Resize using torch interpolation
        resized_tensor = F.interpolate(
            frame_tensor,
            size=(self.img_size, self.img_size),
            mode='nearest'
        )
        
        # Convert back to numpy uint8
        resized_frame = resized_tensor.squeeze().numpy().astype(np.uint8)
        
        return resized_frame

    def _stack_frames(self) -> torch.Tensor:
        """Stack frames in buffer to tensor.
        
        Returns:
            Stacked frames tensor of shape (1, K, H, W) in range [0, 1]
        """
        if len(self.frame_buffer) == 0:
            # Return zero tensor if no frames
            return torch.zeros(
                (1, self.stack, self.img_size, self.img_size),
                dtype=torch.float32,
                device=self.device
            )
        
        # Pad with last frame if buffer not full
        frames = list(self.frame_buffer)
        while len(frames) < self.stack:
            frames.insert(0, frames[0])  # Repeat first frame
        
        # Stack frames
        stacked_array = np.stack(frames, axis=0)  # (K, H, W)
        
        # Convert to tensor and normalize to [0, 1]
        stacked_tensor = torch.from_numpy(stacked_array).float() / 255.0
        
        # Add batch dimension and move to device
        stacked_tensor = stacked_tensor.unsqueeze(0).to(self.device)  # (1, K, H, W)
        
        return stacked_tensor

    def _calculate_frame_delta(
        self, 
        current_frame: np.ndarray, 
        previous_frame: np.ndarray
    ) -> float:
        """Calculate normalized frame difference.
        
        Args:
            current_frame: Current frame
            previous_frame: Previous frame
            
        Returns:
            Normalized mean absolute difference [0, 1]
        """
        if current_frame.shape != previous_frame.shape:
            return 0.0
        
        # Calculate mean absolute difference
        diff = np.abs(current_frame.astype(float) - previous_frame.astype(float))
        mean_diff = np.mean(diff)
        
        # Normalize to [0, 1]
        normalized_diff = mean_diff / 255.0
        
        return float(normalized_diff)

    def get_output_shape(self) -> tuple:
        """Get output tensor shape.
        
        Returns:
            Output shape tuple (batch, channels, height, width)
        """
        return (1, self.stack, self.img_size, self.img_size)

    def get_frame_delta(self) -> float:
        """Get last calculated frame delta.
        
        Returns:
            Last frame delta value
        """
        return self.last_frame_delta


class VectorAdapter:
    """Adapter for vector/tabular inputs."""

    def __init__(
        self,
        input_dim: int,
        device: str = "cpu",
    ) -> None:
        """Initialize vector adapter.
        
        Args:
            input_dim: Input vector dimension
            device: Torch device for processing
        """
        self.input_dim = input_dim
        self.device = device
        
        logger.info(f"VectorAdapter initialized: input_dim={input_dim}, device={device}")

    def adapt(self, observation: np.ndarray) -> torch.Tensor:
        """Adapt vector observation to tensor format.
        
        Args:
            observation: Raw vector observation
            
        Returns:
            Processed tensor ready for encoder
        """
        # Convert to tensor
        if isinstance(observation, torch.Tensor):
            obs_tensor = observation.to(self.device)
        else:
            obs_tensor = torch.from_numpy(np.array(observation)).float().to(self.device)
        
        # Ensure correct shape
        if obs_tensor.dim() == 0:  # Scalar
            obs_tensor = obs_tensor.unsqueeze(0)
        elif obs_tensor.dim() > 1:  # Multi-dimensional
            obs_tensor = obs_tensor.flatten()
        
        # Pad or truncate to expected dimension
        if obs_tensor.size(0) < self.input_dim:
            # Pad with zeros
            padding = torch.zeros(self.input_dim - obs_tensor.size(0), device=self.device)
            obs_tensor = torch.cat([obs_tensor, padding])
        elif obs_tensor.size(0) > self.input_dim:
            # Truncate
            obs_tensor = obs_tensor[:self.input_dim]
        
        return obs_tensor

    def get_output_shape(self) -> tuple:
        """Get output tensor shape.
        
        Returns:
            Output shape tuple
        """
        return (self.input_dim,)


class AudioAdapter:
    """Adapter for audio/signal inputs (placeholder for future implementation)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_length: int = 1024,
        device: str = "cpu",
    ) -> None:
        """Initialize audio adapter.
        
        Args:
            sample_rate: Audio sample rate
            frame_length: Frame length for processing
            device: Torch device for processing
        """
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.device = device
        
        logger.info(
            f"AudioAdapter initialized: sample_rate={sample_rate}, "
            f"frame_length={frame_length}, device={device}"
        )
        
        # TODO: Implement audio processing (spectrograms, MFCC, etc.)
        raise NotImplementedError("AudioAdapter is not yet implemented")

    def adapt(self, audio_data: np.ndarray) -> torch.Tensor:
        """Adapt audio data to tensor format.
        
        Args:
            audio_data: Raw audio data
            
        Returns:
            Processed tensor ready for encoder
        """
        # TODO: Implement audio preprocessing
        raise NotImplementedError("AudioAdapter is not yet implemented")


def create_adapter(modality: str, **kwargs):
    """Factory function to create appropriate adapter.
    
    Args:
        modality: Input modality type
        **kwargs: Adapter-specific arguments
        
    Returns:
        Configured adapter instance
    """
    if modality.lower() == "vision":
        return VisionAdapter(**kwargs)
    elif modality.lower() == "vector":
        return VectorAdapter(**kwargs)
    elif modality.lower() == "audio":
        return AudioAdapter(**kwargs)
    else:
        raise ValueError(f"Unsupported modality: {modality}")

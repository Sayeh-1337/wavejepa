"""Integration tests for ViZDoom with ViT encoder."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from wavejepa.infrastructure.perception.vit_encoder import ViTEncoder
from wavejepa.infrastructure.perception.adapters import VisionAdapter
from wavejepa.application.replay_pixel import PixelReplayBuffer
from wavejepa.config.schemas import WaveJEPAConfig, PerceptionConfig, GridConfig
from wavejepa.application.training import create_encoder


# Skip tests if ViZDoom is not available
try:
    import vizdoom as vzd
    from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv, create_vizdoom_env
    VIZDOOM_AVAILABLE = True
except ImportError:
    VIZDOOM_AVAILABLE = False


@pytest.mark.skipif(not VIZDOOM_AVAILABLE, reason="ViZDoom not installed")
@pytest.mark.integration
class TestViZDoomViTIntegration:
    """Integration tests for ViZDoom with ViT encoder."""
    
    def test_vizdoom_env_frame_output(self):
        """Test that ViZDoom environment outputs correct frame format."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        try:
            # Reset environment
            frame, info = env.reset()
            
            # Check frame properties
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (128, 128)
            assert frame.dtype == np.uint8
            assert 0 <= frame.min() <= frame.max() <= 255
            
            # Take a step
            action = 0  # LEFT
            next_frame, reward, terminated, truncated, info = env.step(action)
            
            # Check next frame
            assert isinstance(next_frame, np.ndarray)
            assert next_frame.shape == (128, 128)
            assert next_frame.dtype == np.uint8
            
        finally:
            env.close()
    
    def test_vision_adapter_with_vizdoom_frames(self):
        """Test VisionAdapter with ViZDoom frames."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        adapter = VisionAdapter(
            img_size=128,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        try:
            # Reset environment and adapter
            frame, info = env.reset()
            obs_tensor = adapter.reset(frame)
            
            # Check adapter output
            assert isinstance(obs_tensor, torch.Tensor)
            assert obs_tensor.shape == (1, 4, 128, 128)  # (B, K, H, W)
            assert obs_tensor.dtype == torch.float32
            assert 0 <= obs_tensor.min() <= obs_tensor.max() <= 1  # Normalized [0, 1]
            
            # Take several steps to fill frame buffer
            for _ in range(5):
                action = np.random.randint(0, 3)
                next_frame, reward, terminated, truncated, info = env.step(action)
                obs_tensor = adapter.append(next_frame)
                
                assert obs_tensor.shape == (1, 4, 128, 128)
                assert obs_tensor.dtype == torch.float32
                
                if terminated or truncated:
                    break
                    
        finally:
            env.close()
    
    @pytest.mark.slow
    def test_vit_encoder_with_vizdoom_data(self):
        """Test ViT encoder with ViZDoom frame data."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=128,
            patch_size=16,
            embed_dim=256,
            depth=6,
            num_heads=8,
            out_channels=64,
            device="cpu"
        )
        
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        adapter = VisionAdapter(
            img_size=128,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        try:
            # Get some real frame data
            frame, info = env.reset()
            obs_tensor = adapter.reset(frame)
            
            # Forward through ViT encoder
            with torch.no_grad():
                latent_grid = encoder.forward(obs_tensor)
            
            # Check output
            assert latent_grid.shape == (1, 64, 8, 8)  # (B, C, H, W)
            assert latent_grid.dtype == torch.float32
            assert not torch.isnan(latent_grid).any()
            assert not torch.isinf(latent_grid).any()
            
            # Test batch processing
            batch_frames = []
            for _ in range(3):
                action = np.random.randint(0, 3)
                next_frame, reward, terminated, truncated, info = env.step(action)
                obs_tensor = adapter.append(next_frame)
                batch_frames.append(obs_tensor)
                
                if terminated or truncated:
                    break
            
            if batch_frames:
                batch_tensor = torch.cat(batch_frames, dim=0)  # (B, K, H, W)
                
                with torch.no_grad():
                    batch_latents = encoder.forward(batch_tensor)
                
                assert batch_latents.shape[0] == len(batch_frames)
                assert batch_latents.shape[1:] == (64, 8, 8)
                
        finally:
            env.close()
    
    @pytest.mark.slow
    def test_pixel_replay_buffer_with_vizdoom(self):
        """Test PixelReplayBuffer with ViZDoom data."""
        replay_buffer = PixelReplayBuffer(
            capacity=1000,
            H=128,
            W=128,
            K=4,
            batch_size=32,
            seed=42
        )
        
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        adapter = VisionAdapter(
            img_size=128,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        try:
            # Collect some experiences
            frame, info = env.reset()
            obs_tensor = adapter.reset(frame)
            
            for _ in range(50):  # Collect 50 experiences
                action = np.random.randint(0, 3)
                next_frame, reward, terminated, truncated, info = env.step(action)
                next_obs_tensor = adapter.append(next_frame)
                
                # Convert to uint8 for storage
                obs_uint8 = (obs_tensor.squeeze(0).numpy() * 255).astype(np.uint8)
                next_obs_uint8 = (next_obs_tensor.squeeze(0).numpy() * 255).astype(np.uint8)
                
                # Store in replay buffer
                replay_buffer.add(
                    observation=obs_uint8,
                    action=action,
                    intrinsic_cost=0.1,  # Dummy intrinsic cost
                    next_observation=next_obs_uint8,
                    done=terminated or truncated
                )
                
                obs_tensor = next_obs_tensor
                
                if terminated or truncated:
                    frame, info = env.reset()
                    obs_tensor = adapter.reset(frame)
            
            # Test sampling
            assert len(replay_buffer) >= 32
            batch = replay_buffer.sample(16)
            
            # Check batch format
            assert batch["observations"].shape == (16, 4, 128, 128)
            assert batch["next_observations"].shape == (16, 4, 128, 128)
            assert batch["actions"].shape == (16,)
            assert batch["intrinsic_costs"].shape == (16,)
            assert batch["dones"].shape == (16,)
            
            # Check data ranges
            assert 0 <= batch["observations"].min() <= batch["observations"].max() <= 1
            assert 0 <= batch["next_observations"].min() <= batch["next_observations"].max() <= 1
            
        finally:
            env.close()
    
    @pytest.mark.slow
    def test_end_to_end_vit_pipeline(self):
        """Test complete ViT pipeline with ViZDoom."""
        # Create configuration
        config = WaveJEPAConfig(
            perception=PerceptionConfig(
                modality="vision",
                encoder_type="vit",
                input_channels=4,
                input_height=128,
                input_width=128,
                patch_size=16,
                vit_dim=256,
                vit_depth=6,
                vit_heads=8
            ),
            grid=GridConfig(
                channels=64,
                height=8,
                width=8
            )
        )
        
        # Create encoder using factory
        encoder = create_encoder(config, device="cpu")
        assert isinstance(encoder, ViTEncoder)
        
        # Create environment and adapter
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        adapter = VisionAdapter(
            img_size=128,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        replay_buffer = PixelReplayBuffer(
            capacity=500,
            H=128,
            W=128,
            K=4,
            batch_size=16,
            seed=42
        )
        
        try:
            # Run a short episode
            frame, info = env.reset()
            obs_tensor = adapter.reset(frame)
            
            episode_length = 0
            max_steps = 20
            
            while episode_length < max_steps:
                # Encode observation
                with torch.no_grad():
                    latent_grid = encoder.encode(obs_tensor.squeeze(0))  # Remove batch dim
                
                # Check latent grid
                if hasattr(latent_grid, 'data'):
                    grid_data = latent_grid.data
                else:
                    grid_data = latent_grid
                assert grid_data.shape == (64, 8, 8)
                
                # Take random action
                action = np.random.randint(0, 3)
                next_frame, reward, terminated, truncated, info = env.step(action)
                next_obs_tensor = adapter.append(next_frame)
                
                # Store experience
                obs_uint8 = (obs_tensor.squeeze(0).numpy() * 255).astype(np.uint8)
                next_obs_uint8 = (next_obs_tensor.squeeze(0).numpy() * 255).astype(np.uint8)
                
                replay_buffer.add(
                    observation=obs_uint8,
                    action=action,
                    intrinsic_cost=0.05,
                    next_observation=next_obs_uint8,
                    done=terminated or truncated
                )
                
                obs_tensor = next_obs_tensor
                episode_length += 1
                
                if terminated or truncated:
                    break
            
            # Test batch processing from replay buffer
            if len(replay_buffer) >= 8:
                batch = replay_buffer.sample(8)
                
                with torch.no_grad():
                    batch_latents = encoder.forward(batch["observations"])
                
                assert batch_latents.shape == (8, 64, 8, 8)
                assert not torch.isnan(batch_latents).any()
                
        finally:
            env.close()


class TestViTEncoderMockIntegration:
    """Test ViT encoder with mocked ViZDoom for broader testing."""
    
    def test_vit_encoder_with_mock_frames(self):
        """Test ViT encoder with mock frame data."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=128,
            patch_size=16,
            embed_dim=256,
            depth=3,  # Smaller for testing
            num_heads=8,
            out_channels=64,
            device="cpu"
        )
        
        adapter = VisionAdapter(
            img_size=128,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        # Create mock frame sequence
        np.random.seed(42)
        frames = []
        for i in range(10):
            # Create realistic-looking frames with some spatial structure
            frame = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
            
            # Add some structure (simple gradient)
            y, x = np.ogrid[:128, :128]
            mask = (x + y) // 4
            frame = np.clip(frame + mask, 0, 255).astype(np.uint8)
            
            frames.append(frame)
        
        # Process frames through adapter
        obs_tensor = adapter.reset(frames[0])
        
        # Test encoding
        with torch.no_grad():
            latent = encoder.encode(obs_tensor.squeeze(0))
        
        if hasattr(latent, 'data'):
            latent_data = latent.data
        else:
            latent_data = latent
            
        assert latent_data.shape == (64, 8, 8)
        
        # Process remaining frames
        latents = []
        for frame in frames[1:]:
            obs_tensor = adapter.append(frame)
            
            with torch.no_grad():
                latent = encoder.encode(obs_tensor.squeeze(0))
            
            if hasattr(latent, 'data'):
                latent_data = latent.data
            else:
                latent_data = latent
                
            latents.append(latent_data)
        
        # Check all latents have correct shape
        for latent_data in latents:
            assert latent_data.shape == (64, 8, 8)
            assert not torch.isnan(latent_data).any()
    
    def test_vit_encoder_training_mode(self):
        """Test ViT encoder in training mode."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=64,  # Smaller for testing
            patch_size=16,
            embed_dim=128,
            depth=2,
            num_heads=4,
            out_channels=32,
            device="cpu"
        )
        
        # Set to training mode
        encoder.train()
        
        # Create batch of mock data
        batch_size = 4
        x = torch.randn(batch_size, 4, 64, 64, requires_grad=True)
        
        # Forward pass
        output = encoder.forward(x)
        assert output.shape == (batch_size, 32, 4, 4)
        
        # Backward pass
        loss = output.mean()
        loss.backward()
        
        # Check gradients
        assert x.grad is not None
        for param in encoder.parameters():
            if param.requires_grad:
                assert param.grad is not None
    
    def test_vit_encoder_batch_consistency(self):
        """Test that ViT encoder is consistent across batch sizes."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=64,
            patch_size=16,
            embed_dim=128,
            depth=2,
            num_heads=4,
            out_channels=32,
            device="cpu"
        )
        
        # Set encoder to eval mode for consistent behavior
        encoder.eval()
        
        # Create test data with fixed seed
        torch.manual_seed(456)  # Fixed seed for input generation
        single_input = torch.randn(1, 4, 64, 64)
        batch_input = single_input.repeat(3, 1, 1, 1)  # (3, 4, 64, 64)
        
        with torch.no_grad():
            # Single forward
            single_output = encoder.forward(single_input)
            
            # Batch forward
            batch_output = encoder.forward(batch_input)
            
            # Check consistency
            assert single_output.shape == (1, 32, 4, 4)
            assert batch_output.shape == (3, 32, 4, 4)
            
            # First batch element should match single input
            assert torch.allclose(single_output[0], batch_output[0], atol=1e-6)
            
            # All batch elements should be identical (same input)
            for i in range(1, 3):
                assert torch.allclose(batch_output[0], batch_output[i], atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])

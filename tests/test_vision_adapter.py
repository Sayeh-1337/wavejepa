"""Tests for VisionAdapter."""

import pytest
import numpy as np
import torch

from wavejepa.infrastructure.perception.adapters import VisionAdapter, create_adapter


class TestVisionAdapter:
    """Test VisionAdapter functionality."""

    def test_adapter_creation(self):
        """Test basic adapter creation."""
        adapter = VisionAdapter(
            img_size=64,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        assert adapter.img_size == 64
        assert adapter.stack == 4
        assert adapter.keep_grayscale is True
        assert adapter.device == "cpu"
        assert len(adapter.frame_buffer) == 0

    def test_reset_with_grayscale_frame(self):
        """Test reset with grayscale frame."""
        adapter = VisionAdapter(img_size=96, stack=4, device="cpu")
        
        # Create mock grayscale frame
        frame = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        
        stacked_tensor = adapter.reset(frame)
        
        # Check output shape and type
        assert isinstance(stacked_tensor, torch.Tensor)
        assert stacked_tensor.shape == (1, 4, 96, 96)
        assert stacked_tensor.dtype == torch.float32
        assert 0.0 <= stacked_tensor.min() <= stacked_tensor.max() <= 1.0
        
        # Check that buffer is filled
        assert len(adapter.frame_buffer) == 4

    def test_reset_with_rgb_frame(self):
        """Test reset with RGB frame."""
        adapter = VisionAdapter(img_size=64, stack=3, keep_grayscale=True, device="cpu")
        
        # Create mock RGB frame
        frame = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        
        stacked_tensor = adapter.reset(frame)
        
        # Should convert to grayscale
        assert stacked_tensor.shape == (1, 3, 64, 64)
        assert 0.0 <= stacked_tensor.min() <= stacked_tensor.max() <= 1.0

    def test_append_frames(self):
        """Test appending frames and frame stacking."""
        adapter = VisionAdapter(img_size=32, stack=3, device="cpu")
        
        # Initialize with first frame
        frame1 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        stacked1 = adapter.reset(frame1)
        
        # Add second frame
        frame2 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        stacked2 = adapter.append(frame2)
        
        # Check that shape is consistent
        assert stacked2.shape == (1, 3, 32, 32)
        
        # Check that frames are different (statistically very likely)
        assert not torch.equal(stacked1, stacked2)
        
        # Add third frame
        frame3 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        stacked3 = adapter.append(frame3)
        
        assert stacked3.shape == (1, 3, 32, 32)

    def test_frame_delta_calculation(self):
        """Test frame delta calculation."""
        adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
        
        # Start with black frame
        frame1 = np.zeros((64, 64), dtype=np.uint8)
        adapter.reset(frame1)
        assert adapter.get_frame_delta() == 0.0  # No previous frame
        
        # Add white frame (maximum change)
        frame2 = np.full((64, 64), 255, dtype=np.uint8)
        adapter.append(frame2)
        delta = adapter.get_frame_delta()
        
        # Should be close to 1.0 (maximum normalized difference)
        assert 0.9 <= delta <= 1.0
        
        # Add same frame (no change)
        adapter.append(frame2)
        delta = adapter.get_frame_delta()
        assert delta == 0.0

    def test_different_input_shapes(self):
        """Test handling different input shapes."""
        adapter = VisionAdapter(img_size=48, stack=2, device="cpu")
        
        # Test with different input sizes
        shapes = [
            (32, 32),      # Square, smaller
            (128, 128),    # Square, larger
            (64, 128),     # Rectangular
            (200, 100),    # Different aspect ratio
        ]
        
        for shape in shapes:
            frame = np.random.randint(0, 255, shape, dtype=np.uint8)
            stacked = adapter.reset(frame)
            
            # Output should always be resized to target size
            assert stacked.shape == (1, 2, 48, 48)
            assert 0.0 <= stacked.min() <= stacked.max() <= 1.0

    def test_tensor_input(self):
        """Test handling tensor input."""
        adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
        
        # Create tensor input
        frame_tensor = torch.randint(0, 256, (64, 64), dtype=torch.uint8)
        
        stacked = adapter.reset(frame_tensor)
        assert stacked.shape == (1, 2, 64, 64)

    def test_float_tensor_input(self):
        """Test handling float tensor input (already normalized)."""
        adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
        
        # Create float tensor input in [0, 1] range
        frame_tensor = torch.rand(64, 64, dtype=torch.float32)
        
        stacked = adapter.reset(frame_tensor)
        assert stacked.shape == (1, 2, 64, 64)

    def test_buffer_overflow(self):
        """Test that frame buffer correctly handles overflow."""
        adapter = VisionAdapter(img_size=32, stack=3, device="cpu")
        
        # Add more frames than stack size
        frames = []
        for i in range(5):
            frame = np.full((32, 32), i * 50, dtype=np.uint8)  # Different intensity
            frames.append(frame)
            
            if i == 0:
                stacked = adapter.reset(frame)
            else:
                stacked = adapter.append(frame)
        
        # Buffer should only contain last 3 frames
        assert len(adapter.frame_buffer) == 3
        
        # Check that only recent frames are in the buffer
        last_frame = adapter.frame_buffer[-1]
        assert np.array_equal(last_frame, frames[-1])

    def test_device_handling(self):
        """Test proper device handling."""
        if torch.cuda.is_available():
            adapter = VisionAdapter(img_size=64, stack=2, device="cuda")
            
            frame = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
            stacked = adapter.reset(frame)
            
            assert stacked.device.type == "cuda"
        else:
            # Test CPU device
            adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
            
            frame = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
            stacked = adapter.reset(frame)
            
            assert stacked.device.type == "cpu"

    def test_output_shape_property(self):
        """Test output shape property."""
        adapter = VisionAdapter(img_size=96, stack=4, device="cpu")
        
        expected_shape = (1, 4, 96, 96)
        assert adapter.get_output_shape() == expected_shape

    def test_grayscale_conversion(self):
        """Test RGB to grayscale conversion."""
        adapter = VisionAdapter(img_size=64, stack=2, keep_grayscale=True, device="cpu")
        
        # Create RGB frame
        rgb_frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        
        stacked = adapter.reset(rgb_frame)
        
        # Should be converted to grayscale (single channel stacked)
        assert stacked.shape == (1, 2, 64, 64)

    def test_preprocessing_consistency(self):
        """Test that preprocessing is consistent."""
        adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
        
        # Same frame processed multiple times should give same result
        frame = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        
        stacked1 = adapter.reset(frame.copy())
        stacked2 = adapter.reset(frame.copy())
        
        assert torch.allclose(stacked1, stacked2, atol=1e-6)

    def test_edge_cases(self):
        """Test edge cases and error handling."""
        adapter = VisionAdapter(img_size=64, stack=2, device="cpu")
        
        # Test with zero frame
        zero_frame = np.zeros((64, 64), dtype=np.uint8)
        stacked = adapter.reset(zero_frame)
        assert torch.all(stacked == 0.0)
        
        # Test with max intensity frame
        max_frame = np.full((64, 64), 255, dtype=np.uint8)
        stacked = adapter.reset(max_frame)
        assert torch.all(stacked == 1.0)

    def test_memory_efficiency(self):
        """Test memory efficiency by checking data types."""
        adapter = VisionAdapter(img_size=128, stack=4, device="cpu")
        
        frame = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        stacked = adapter.reset(frame)
        
        # Output tensor should be float32 (not float64)
        assert stacked.dtype == torch.float32
        
        # Internal buffer should store uint8 for memory efficiency
        for buffered_frame in adapter.frame_buffer:
            assert buffered_frame.dtype == np.uint8


class TestVisionAdapterFactory:
    """Test factory function for creating adapters."""

    def test_create_vision_adapter(self):
        """Test creating vision adapter through factory."""
        adapter = create_adapter(
            modality="vision",
            img_size=64,
            stack=4,
            keep_grayscale=True,
            device="cpu"
        )
        
        assert isinstance(adapter, VisionAdapter)
        assert adapter.img_size == 64
        assert adapter.stack == 4

    def test_invalid_modality(self):
        """Test error handling for invalid modality."""
        with pytest.raises(ValueError, match="Unsupported modality"):
            create_adapter(modality="invalid")


class TestVisionAdapterIntegration:
    """Integration tests for VisionAdapter."""

    def test_realistic_video_sequence(self):
        """Test with a realistic sequence of frames."""
        adapter = VisionAdapter(img_size=96, stack=4, device="cpu")
        
        # Simulate a sequence of frames with gradual changes
        base_frame = np.random.randint(50, 200, (128, 128), dtype=np.uint8)
        
        # Initialize
        stacked = adapter.reset(base_frame)
        assert stacked.shape == (1, 4, 96, 96)
        
        # Add sequence of gradually changing frames
        for i in range(10):
            # Add small random noise to simulate camera movement
            noise = np.random.randint(-10, 10, (128, 128), dtype=np.int16)
            noisy_frame = np.clip(base_frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            stacked = adapter.append(noisy_frame)
            
            # Check frame delta is reasonable for small changes
            delta = adapter.get_frame_delta()
            assert 0.0 <= delta <= 0.2  # Small changes should have small deltas

    def test_performance_benchmark(self):
        """Basic performance test."""
        adapter = VisionAdapter(img_size=128, stack=4, device="cpu")
        
        frame = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        
        import time
        
        # Time the reset operation
        start_time = time.time()
        stacked = adapter.reset(frame)
        reset_time = time.time() - start_time
        
        # Should be reasonably fast (less than 100ms on CPU)
        assert reset_time < 0.1
        
        # Time append operations
        start_time = time.time()
        for _ in range(10):
            frame = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            stacked = adapter.append(frame)
        append_time = time.time() - start_time
        
        # Should process 10 frames in reasonable time
        assert append_time < 1.0

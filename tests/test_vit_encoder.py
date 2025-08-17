"""Tests for ViT encoder implementation."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.perception.vit_encoder import (
    ViTEncoder, 
    ViTGridProjector,
    PatchEmbedding,
    PositionalEncoding2D,
    MultiHeadSelfAttention,
    TransformerBlock,
    create_vit_encoder
)
from wavejepa.config.schemas import PerceptionConfig, GridConfig


class TestPatchEmbedding:
    """Test patch embedding layer."""
    
    def test_patch_embedding_forward(self):
        """Test patch embedding forward pass."""
        patch_embed = PatchEmbedding(
            img_size=128,
            patch_size=16,
            in_channels=4,
            embed_dim=256
        )
        
        # Test input shape
        x = torch.randn(2, 4, 128, 128)
        output = patch_embed(x)
        
        # Should output (B, num_patches, embed_dim)
        expected_num_patches = (128 // 16) * (128 // 16)  # 8 * 8 = 64
        assert output.shape == (2, expected_num_patches, 256)
    
    def test_patch_embedding_different_sizes(self):
        """Test patch embedding with different sizes."""
        # Test 64x64 with patch size 8
        patch_embed = PatchEmbedding(
            img_size=64,
            patch_size=8,
            in_channels=3,
            embed_dim=128
        )
        
        x = torch.randn(1, 3, 64, 64)
        output = patch_embed(x)
        
        expected_num_patches = (64 // 8) * (64 // 8)  # 8 * 8 = 64
        assert output.shape == (1, expected_num_patches, 128)


class TestPositionalEncoding2D:
    """Test 2D positional encoding."""
    
    def test_positional_encoding_forward(self):
        """Test positional encoding forward pass."""
        pos_enc = PositionalEncoding2D(embed_dim=256, max_len=100)
        
        # Test input
        x = torch.randn(2, 64, 256)  # (B, num_patches, embed_dim)
        output = pos_enc(x)
        
        # Should preserve shape
        assert output.shape == x.shape
        
        # Should add positional encoding (not equal to input)
        assert not torch.allclose(output, x)
    
    def test_positional_encoding_deterministic(self):
        """Test that positional encoding is deterministic."""
        pos_enc = PositionalEncoding2D(embed_dim=128, max_len=50)
        
        x = torch.randn(1, 25, 128)
        output1 = pos_enc(x)
        output2 = pos_enc(x)
        
        # Should be identical
        assert torch.allclose(output1, output2)


class TestMultiHeadSelfAttention:
    """Test multi-head self-attention."""
    
    def test_mhsa_forward(self):
        """Test MHSA forward pass."""
        mhsa = MultiHeadSelfAttention(embed_dim=256, num_heads=8)
        
        x = torch.randn(2, 64, 256)
        output = mhsa(x)
        
        # Should preserve shape
        assert output.shape == x.shape
    
    def test_mhsa_different_heads(self):
        """Test MHSA with different numbers of heads."""
        for num_heads in [4, 8, 16]:
            embed_dim = 256
            assert embed_dim % num_heads == 0  # Sanity check
            
            mhsa = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads)
            x = torch.randn(1, 32, embed_dim)
            output = mhsa(x)
            
            assert output.shape == x.shape


class TestTransformerBlock:
    """Test transformer block."""
    
    def test_transformer_block_forward(self):
        """Test transformer block forward pass."""
        block = TransformerBlock(embed_dim=256, num_heads=8)
        
        x = torch.randn(2, 64, 256)
        output = block(x)
        
        # Should preserve shape
        assert output.shape == x.shape


class TestViTGridProjector:
    """Test ViT grid projector."""
    
    def test_projector_forward(self):
        """Test grid projector forward pass."""
        projector = ViTGridProjector(embed_dim=256, out_channels=64)
        
        # Input in grid format (B, embed_dim, H, W)
        x = torch.randn(2, 256, 8, 8)
        output = projector(x)
        
        # Should project to target channels
        assert output.shape == (2, 64, 8, 8)


class TestViTEncoder:
    """Test complete ViT encoder."""
    
    def test_vit_encoder_forward(self):
        """Test ViT encoder forward pass."""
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
        
        # Test input (B, K, H, W)
        x = torch.randn(2, 4, 128, 128)
        output = encoder.forward(x)
        
        # Should output grid format (B, out_channels, grid_h, grid_w)
        expected_grid_h = 128 // 16  # 8
        expected_grid_w = 128 // 16  # 8
        assert output.shape == (2, 64, expected_grid_h, expected_grid_w)
    
    def test_vit_encoder_encode(self):
        """Test ViT encoder encode method (inference)."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=128,
            patch_size=16,
            embed_dim=256,
            depth=3,  # Smaller for faster testing
            num_heads=8,
            out_channels=64,
            device="cpu"
        )
        
        # Test single observation
        x = torch.randn(4, 128, 128)  # (K, H, W)
        
        with torch.no_grad():
            latent = encoder.encode(x)
        
        # Should output LatentGrid
        assert hasattr(latent, 'data') or torch.is_tensor(latent)
        if hasattr(latent, 'data'):
            grid_data = latent.data
        else:
            grid_data = latent
            
        expected_shape = (64, 8, 8)  # (C, H, W)
        assert grid_data.shape == expected_shape
    
    def test_vit_encoder_different_configs(self):
        """Test ViT encoder with different configurations."""
        configs = [
            {"img_size": 64, "patch_size": 8, "embed_dim": 128, "depth": 2, "num_heads": 4},
            {"img_size": 96, "patch_size": 16, "embed_dim": 192, "depth": 4, "num_heads": 6},
            {"img_size": 128, "patch_size": 16, "embed_dim": 256, "depth": 6, "num_heads": 8},
        ]
        
        for config in configs:
            encoder = ViTEncoder(
                in_channels=4,
                out_channels=64,
                device="cpu",
                **config
            )
            
            x = torch.randn(1, 4, config["img_size"], config["img_size"])
            output = encoder.forward(x)
            
            expected_h = config["img_size"] // config["patch_size"]
            expected_w = config["img_size"] // config["patch_size"]
            assert output.shape == (1, 64, expected_h, expected_w)
    
    @pytest.mark.slow
    def test_vit_encoder_gradient_flow(self):
        """Test that gradients flow properly through ViT encoder."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=64,  # Smaller for faster testing
            patch_size=16,
            embed_dim=128,
            depth=2,
            num_heads=4,
            out_channels=32,
            device="cpu"
        )
        
        x = torch.randn(1, 4, 64, 64, requires_grad=True)
        output = encoder.forward(x)
        
        # Compute dummy loss
        loss = output.mean()
        loss.backward()
        
        # Check that input gradients exist
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
        
        # Check that encoder parameters have gradients
        for param in encoder.parameters():
            if param.requires_grad:
                assert param.grad is not None


class TestViTEncoderFactory:
    """Test ViT encoder factory function."""
    
    def test_create_vit_encoder_from_configs(self):
        """Test creating ViT encoder from configuration objects."""
        perception_config = PerceptionConfig(
            modality="vision",
            encoder_type="vit",
            input_channels=4,
            input_height=128,
            input_width=128,
            patch_size=16,
            vit_dim=256,
            vit_depth=6,
            vit_heads=8
        )
        
        grid_config = GridConfig(
            channels=64,
            height=8,
            width=8
        )
        
        encoder = create_vit_encoder(
            perception_config=perception_config,
            grid_config=grid_config,
            device="cpu"
        )
        
        # Test that it works
        x = torch.randn(1, 4, 128, 128)
        output = encoder.forward(x)
        assert output.shape == (1, 64, 8, 8)
        
        # Check configuration was applied correctly
        assert encoder.in_channels == 4
        assert encoder.img_size == 128
        assert encoder.patch_size == 16
        assert encoder.embed_dim == 256
        assert encoder.depth == 6
        assert encoder.num_heads == 8
        assert encoder.out_channels == 64


class TestViTEncoderIntegration:
    """Integration tests for ViT encoder."""
    
    def test_vit_encoder_output_compatibility(self):
        """Test that ViT encoder outputs are compatible with expected format."""
        encoder = ViTEncoder(
            in_channels=4,
            img_size=128,
            patch_size=16,
            embed_dim=256,
            depth=3,
            num_heads=8,
            out_channels=64,
            device="cpu"
        )
        
        # Test batch processing
        batch_size = 4
        x = torch.randn(batch_size, 4, 128, 128)
        output = encoder.forward(x)
        
        # Check output properties
        assert output.shape == (batch_size, 64, 8, 8)
        assert output.dtype == torch.float32
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    @pytest.mark.slow
    def test_vit_encoder_memory_efficiency(self):
        """Test memory usage of ViT encoder."""
        # Small encoder for memory testing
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
        
        # Count parameters
        num_params = sum(p.numel() for p in encoder.parameters())
        print(f"ViT encoder parameters: {num_params:,}")
        
        # Test inference doesn't accumulate memory
        with torch.no_grad():
            for _ in range(10):
                x = torch.randn(1, 4, 64, 64)
                output = encoder.forward(x)
                del x, output
    
    def test_vit_encoder_reproducibility(self):
        """Test that ViT encoder is reproducible with fixed seed."""
        torch.manual_seed(42)
        encoder1 = ViTEncoder(
            in_channels=4,
            img_size=64,
            patch_size=16,
            embed_dim=128,
            depth=2,
            num_heads=4,
            out_channels=32,
            device="cpu"
        )
        
        torch.manual_seed(42)
        encoder2 = ViTEncoder(
            in_channels=4,
            img_size=64,
            patch_size=16,
            embed_dim=128,
            depth=2,
            num_heads=4,
            out_channels=32,
            device="cpu"
        )
        
        # Set both encoders to eval mode for consistent behavior
        encoder1.eval()
        encoder2.eval()
        
        # Test same initialization with fixed input
        torch.manual_seed(123)  # Fixed seed for input generation
        x = torch.randn(1, 4, 64, 64)
        
        with torch.no_grad():
            output1 = encoder1.forward(x)
            output2 = encoder2.forward(x)
        
        assert torch.allclose(output1, output2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])

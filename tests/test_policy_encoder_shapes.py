"""Tests for policy and encoder shape compatibility."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.perception.impala_encoder import ImpalaEncoder, ImpalaEncoderWithRNN
from wavejepa.infrastructure.policy.actor_critic import ActorCriticPolicy, APPOActorCritic
from wavejepa.infrastructure.rnn.core_lstm import CoreLSTM, CoreGRU


class TestImpalaEncoder:
    """Test cases for the IMPALA encoder."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.encoder = ImpalaEncoder(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            input_height=72,
            input_width=128
        )
    
    def test_encoder_initialization(self):
        """Test encoder initialization."""
        assert self.encoder.in_channels == 4
        assert self.encoder.base_channels == 16
        assert self.encoder.latent_dim == 256
        assert self.encoder.input_height == 72
        assert self.encoder.input_width == 128
    
    def test_encoder_forward_shape(self):
        """Test encoder forward pass shape."""
        # Test single sample
        x = torch.randn(4, 72, 128)  # (C, H, W)
        output = self.encoder(x)
        
        assert output.shape == (1, 256)  # (batch_size, latent_dim)
        
        # Test batch
        x = torch.randn(8, 4, 72, 128)  # (batch_size, C, H, W)
        output = self.encoder(x)
        
        assert output.shape == (8, 256)  # (batch_size, latent_dim)
    
    def test_encoder_normalization(self):
        """Test input normalization."""
        # Test with values > 1.0 (should be normalized)
        x = torch.randn(4, 72, 128) * 255.0
        output = self.encoder(x)
        
        assert output.shape == (1, 256)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_encoder_output_shape_property(self):
        """Test output shape property."""
        output_shape = self.encoder.output_shape
        assert output_shape == (256, 1, 1)  # (C, H, W) for compatibility
    
    def test_feature_maps(self):
        """Test feature map extraction."""
        x = torch.randn(4, 72, 128)
        feature_maps = self.encoder.get_feature_maps(x)
        
        # Should be the output of the last conv layer
        expected_height = 72 // 8  # 3 blocks with pool_size=2
        expected_width = 128 // 8
        expected_channels = 32  # base_channels * 2
        
        assert feature_maps.shape == (1, expected_channels, expected_height, expected_width)


class TestImpalaEncoderWithRNN:
    """Test cases for the IMPALA encoder with RNN."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.encoder = ImpalaEncoderWithRNN(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            rnn_hidden_size=256,
            use_rnn=True,
            rnn_type="lstm",
            input_height=72,
            input_width=128
        )
    
    def test_encoder_with_rnn_initialization(self):
        """Test encoder with RNN initialization."""
        assert self.encoder.in_channels == 4
        assert self.encoder.latent_dim == 256
        assert self.encoder.rnn_hidden_size == 256
        assert self.encoder.use_rnn == True
        assert self.encoder.rnn_type == "lstm"
    
    def test_encoder_with_rnn_forward(self):
        """Test encoder with RNN forward pass."""
        x = torch.randn(4, 72, 128)
        
        # Forward without hidden state
        output, hidden = self.encoder(x)
        
        assert output.shape == (1, 256)
        assert isinstance(hidden, tuple)  # LSTM returns (h, c)
        assert len(hidden) == 2
        assert hidden[0].shape == (1, 1, 256)  # (num_layers, batch_size, hidden_size)
        assert hidden[1].shape == (1, 1, 256)
    
    def test_encoder_with_rnn_hidden_state(self):
        """Test encoder with RNN using hidden state."""
        x = torch.randn(4, 72, 128)
        
        # Initial forward pass
        output1, hidden1 = self.encoder(x)
        
        # Second forward pass with previous hidden state
        output2, hidden2 = self.encoder(x, hidden1)
        
        assert output1.shape == output2.shape
        assert hidden1[0].shape == hidden2[0].shape
        assert hidden1[1].shape == hidden2[1].shape
    
    def test_encoder_without_rnn(self):
        """Test encoder without RNN."""
        encoder_no_rnn = ImpalaEncoderWithRNN(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            use_rnn=False,
            input_height=72,
            input_width=128
        )
        
        x = torch.randn(4, 72, 128)
        output, hidden = encoder_no_rnn(x)
        
        assert output.shape == (1, 256)
        assert hidden is None
    
    def test_reset_hidden(self):
        """Test hidden state reset."""
        hidden = self.encoder.reset_hidden(batch_size=4)
        
        assert isinstance(hidden, tuple)
        assert len(hidden) == 2
        assert hidden[0].shape == (1, 4, 256)
        assert hidden[1].shape == (1, 4, 256)
    
    def test_hidden_size_property(self):
        """Test hidden size property."""
        assert self.encoder.hidden_size == 256
        
        # Test without RNN
        encoder_no_rnn = ImpalaEncoderWithRNN(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            use_rnn=False
        )
        assert encoder_no_rnn.hidden_size == 0


class TestActorCriticPolicy:
    """Test cases for the actor-critic policy."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.policy = ActorCriticPolicy(
            input_dim=256,
            action_dim=7,
            hidden_dim=256,
            num_layers=2,
            activation="relu",
            action_type="discrete"
        )
    
    def test_policy_initialization(self):
        """Test policy initialization."""
        assert self.policy.input_dim == 256
        assert self.policy.action_dim == 7
        assert self.policy.hidden_dim == 256
        assert self.policy.num_layers == 2
        assert self.policy.activation == "relu"
        assert self.policy.action_type == "discrete"
    
    def test_policy_forward_shape(self):
        """Test policy forward pass shape."""
        x = torch.randn(8, 256)  # (batch_size, input_dim)
        action_logits, value = self.policy(x)
        
        assert action_logits.shape == (8, 7)  # (batch_size, action_dim)
        assert value.shape == (8, 1)  # (batch_size, 1)
    
    def test_policy_act(self):
        """Test policy action sampling."""
        x = torch.randn(256)  # Single sample
        action, info = self.policy.act(x)
        
        assert isinstance(action, int)
        assert 0 <= action < 7
        assert "value" in info
        assert "action_logits" in info
    
    def test_policy_act_deterministic(self):
        """Test deterministic action selection."""
        x = torch.randn(256)
        action, info = self.policy.act(x, deterministic=True)
        
        assert isinstance(action, int)
        assert 0 <= action < 7
    
    def test_policy_log_prob(self):
        """Test log probability computation."""
        x = torch.randn(256)
        action = 3
        
        log_prob = self.policy.log_prob(x, action)
        
        assert isinstance(log_prob, torch.Tensor)
        assert log_prob.dim() == 0  # Scalar
    
    def test_policy_value(self):
        """Test value function."""
        x = torch.randn(256)
        value = self.policy.value(x)
        
        assert isinstance(value, torch.Tensor)
        assert value.shape == () or value.shape == (1,)  # Single value (scalar or 1D)
    
    def test_policy_entropy(self):
        """Test policy entropy."""
        x = torch.randn(256)
        entropy = self.policy.entropy(x)
        
        assert isinstance(entropy, torch.Tensor)
        assert entropy.dim() == 0  # Scalar
        assert entropy > 0  # Entropy should be positive
    
    def test_policy_action_probs(self):
        """Test action probability computation."""
        x = torch.randn(256)
        probs = self.policy.get_action_probs(x)
        
        assert isinstance(probs, torch.Tensor)
        assert probs.shape == (7,)  # (action_dim,)
        assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-6)  # Should sum to 1


class TestAPPOActorCritic:
    """Test cases for the APPO actor-critic policy."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.policy = APPOActorCritic(
            input_dim=256,
            action_dim=7,
            hidden_dim=256,
            num_layers=2,
            activation="relu",
            action_type="discrete",
            use_layer_norm=True,
            use_feature_norm=True
        )
    
    def test_appo_initialization(self):
        """Test APPO policy initialization."""
        assert self.policy.use_layer_norm == True
        assert self.policy.use_feature_norm == True
        assert hasattr(self.policy, 'layer_norms')
        assert hasattr(self.policy, 'feature_norm')
    
    def test_appo_forward(self):
        """Test APPO policy forward pass."""
        x = torch.randn(8, 256)
        action_logits, value = self.policy(x)
        
        assert action_logits.shape == (8, 7)
        assert value.shape == (8, 1)
    
    def test_appo_kl_divergence(self):
        """Test KL divergence computation."""
        x1 = torch.randn(256)
        x2 = torch.randn(256)
        
        kl_div = self.policy.get_kl_divergence(x1, x2)
        
        assert isinstance(kl_div, torch.Tensor)
        assert kl_div.dim() == 0  # Scalar
        assert kl_div >= 0  # KL divergence should be non-negative


class TestMultiBinaryPolicy:
    """Test cases for multi-binary action policy."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.policy = ActorCriticPolicy(
            input_dim=256,
            action_dim=7,
            hidden_dim=256,
            action_type="multi_binary",
            multi_binary=True,
            n_buttons=7
        )
    
    def test_multi_binary_initialization(self):
        """Test multi-binary policy initialization."""
        assert self.policy.action_type == "multi_binary"
        assert self.policy.multi_binary == True
        assert self.policy.n_buttons == 7
    
    def test_multi_binary_act(self):
        """Test multi-binary action sampling."""
        x = torch.randn(256)
        action, info = self.policy.act(x)
        
        assert isinstance(action, np.ndarray)
        assert action.shape == (7,)  # (n_buttons,)
        assert action.dtype in [np.int32, np.int64, np.bool_, np.float32]  # Allow float32 for Bernoulli
    
    def test_multi_binary_log_prob(self):
        """Test multi-binary log probability."""
        x = torch.randn(256)
        action = np.array([1, 0, 1, 0, 1, 0, 1])
        
        log_prob = self.policy.log_prob(x, action)
        
        assert isinstance(log_prob, torch.Tensor)
        assert log_prob.dim() == 0  # Scalar


class TestIntegration:
    """Integration tests for encoder and policy."""
    
    def test_encoder_policy_integration(self):
        """Test that encoder and policy work together."""
        # Create encoder
        encoder = ImpalaEncoder(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            input_height=72,
            input_width=128
        )
        
        # Create policy
        policy = ActorCriticPolicy(
            input_dim=256,
            action_dim=7,
            hidden_dim=256,
            action_type="discrete"
        )
        
        # Test end-to-end
        x = torch.randn(4, 72, 128)  # Input observation
        latent = encoder(x)  # Encode to latent
        action, info = policy.act(latent)  # Get action from policy
        
        assert latent.shape == (1, 256)
        assert isinstance(action, (int, np.integer))  # Allow numpy integer types
        assert 0 <= action < 7
    
    def test_encoder_rnn_policy_integration(self):
        """Test that encoder with RNN and policy work together."""
        # Create encoder with RNN
        encoder = ImpalaEncoderWithRNN(
            in_channels=4,
            base_channels=16,
            latent_dim=256,
            rnn_hidden_size=256,
            use_rnn=True,
            rnn_type="lstm"
        )
        
        # Create policy
        policy = ActorCriticPolicy(
            input_dim=256,
            action_dim=7,
            hidden_dim=256,
            action_type="discrete"
        )
        
        # Test end-to-end
        x = torch.randn(4, 72, 128)
        latent, hidden = encoder(x)  # Encode with RNN
        action, info = policy.act(latent)  # Get action
        
        assert latent.shape == (1, 256)
        assert isinstance(action, (int, np.integer))  # Allow numpy integer types
        assert 0 <= action < 7
        
        # Test with hidden state
        latent2, hidden2 = encoder(x, hidden)
        action2, info2 = policy.act(latent2)
        
        assert latent2.shape == (1, 256)
        assert isinstance(action2, int)

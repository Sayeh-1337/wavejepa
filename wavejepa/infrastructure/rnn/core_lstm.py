"""LSTM core for temporal processing in Mode-1."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import numpy as np


class CoreLSTM(nn.Module):
    """LSTM core for temporal processing."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
        batch_first: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=batch_first
        )
        
        # Projection layer to match input dimension if needed
        if bidirectional:
            self.projection = nn.Linear(hidden_size * 2, input_dim)
        else:
            self.projection = nn.Linear(hidden_size, input_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize LSTM weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
                # Set forget gate bias to 1 for better training
                if 'bias_ih' in name:
                    param.data[param.size(0) // 4:param.size(0) // 2].fill_(1.0)
                elif 'bias_hh' in name:
                    param.data[param.size(0) // 4:param.size(0) // 2].fill_(1.0)
    
    def forward(
        self, 
        x: torch.Tensor, 
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass through LSTM core.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim) or (seq_len, batch_size, input_dim)
            hidden_state: Previous hidden state (h_0, c_0)
            
        Returns:
            Tuple of (output, (h_n, c_n))
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x, hidden_state)
        
        # Project output back to input dimension
        if self.batch_first:
            batch_size, seq_len, hidden_dim = lstm_out.shape
            lstm_out = lstm_out.view(-1, hidden_dim)
            projected = self.projection(lstm_out)
            projected = projected.view(batch_size, seq_len, -1)
        else:
            seq_len, batch_size, hidden_dim = lstm_out.shape
            lstm_out = lstm_out.view(-1, hidden_dim)
            projected = self.projection(lstm_out)
            projected = projected.view(seq_len, batch_size, -1)
        
        return projected, (h_n, c_n)
    
    def reset_hidden(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset hidden state for new episode.
        
        Args:
            batch_size: Batch size for hidden state
            
        Returns:
            Initial hidden state (h_0, c_0)
        """
        num_directions = 2 if self.bidirectional else 1
        h_0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
        c_0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
        
        return h_0, c_0
    



class CoreGRU(nn.Module):
    """GRU core for temporal processing."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
        batch_first: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=batch_first
        )
        
        # Projection layer to match input dimension if needed
        if bidirectional:
            self.projection = nn.Linear(hidden_size * 2, input_dim)
        else:
            self.projection = nn.Linear(hidden_size, input_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize GRU weights."""
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(
        self, 
        x: torch.Tensor, 
        hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through GRU core.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim) or (seq_len, batch_size, input_dim)
            hidden_state: Previous hidden state h_0
            
        Returns:
            Tuple of (output, h_n)
        """
        # GRU forward pass
        gru_out, h_n = self.gru(x, hidden_state)
        
        # Project output back to input dimension
        if self.batch_first:
            batch_size, seq_len, hidden_dim = gru_out.shape
            gru_out = gru_out.view(-1, hidden_dim)
            projected = self.projection(gru_out)
            projected = projected.view(batch_size, seq_len, -1)
        else:
            seq_len, batch_size, hidden_dim = gru_out.shape
            gru_out = gru_out.view(-1, hidden_dim)
            projected = self.projection(gru_out)
            projected = projected.view(seq_len, batch_size, -1)
        
        return projected, h_n
    
    def reset_hidden(self, batch_size: int) -> torch.Tensor:
        """Reset hidden state for new episode.
        
        Args:
            batch_size: Batch size for hidden state
            
        Returns:
            Initial hidden state h_0
        """
        num_directions = 2 if self.bidirectional else 1
        h_0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
        
        return h_0
    
    @property
    def output_size(self) -> int:
        """Get output size."""
        return self.input_dim


class RNNCoreManager:
    """Manager for RNN cores with per-environment hidden states."""
    
    def __init__(self, rnn_core: nn.Module, num_envs: int):
        self.rnn_core = rnn_core
        self.num_envs = num_envs
        self.hidden_states: Dict[int, Any] = {}
        self.reset_all_hidden()
    
    def reset_all_hidden(self) -> None:
        """Reset hidden states for all environments."""
        self.hidden_states.clear()
        for env_id in range(self.num_envs):
            self.hidden_states[env_id] = self.rnn_core.reset_hidden(1)  # batch_size=1 per env
    
    def reset_hidden(self, env_id: int) -> None:
        """Reset hidden state for specific environment.
        
        Args:
            env_id: Environment ID
        """
        self.hidden_states[env_id] = self.rnn_core.reset_hidden(1)
    
    def forward(
        self, 
        x: torch.Tensor, 
        env_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[int, Any]]:
        """Forward pass with per-environment hidden states.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            env_ids: Environment IDs for each sample in batch
            
        Returns:
            Tuple of (output, new_hidden_states)
        """
        batch_size = x.size(0)
        outputs = []
        new_hidden_states = {}
        
        # Process each sample individually to maintain per-env hidden states
        for i in range(batch_size):
            env_id = env_ids[i].item()
            sample_x = x[i:i+1]  # Keep batch dimension
            
            # Get current hidden state for this environment
            hidden_state = self.hidden_states.get(env_id)
            
            # Forward pass
            output, new_hidden = self.rnn_core(sample_x, hidden_state)
            
            outputs.append(output)
            new_hidden_states[env_id] = new_hidden
        
        # Stack outputs
        output = torch.cat(outputs, dim=0)
        
        # Update hidden states
        self.hidden_states.update(new_hidden_states)
        
        return output, new_hidden_states
    
    def get_hidden_state(self, env_id: int) -> Any:
        """Get hidden state for specific environment.
        
        Args:
            env_id: Environment ID
            
        Returns:
            Hidden state for the environment
        """
        return self.hidden_states.get(env_id)
    
    def set_hidden_state(self, env_id: int, hidden_state: Any) -> None:
        """Set hidden state for specific environment.
        
        Args:
            env_id: Environment ID
            hidden_state: New hidden state
        """
        self.hidden_states[env_id] = hidden_state

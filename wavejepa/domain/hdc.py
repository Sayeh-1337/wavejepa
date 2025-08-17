"""Hyperdimensional Computing (HDC) for episodic memory."""

from typing import List, Tuple, Dict, Optional, Union
import random

import torch
import torch.nn.functional as F
import numpy as np

from wavejepa.domain.types import (
    Action,
    ActionSequence,
    HyperVector,
    ActionToken,
    LatentGrid,
    MemoryBundle,
)


class HDCMemory:
    """Hyperdimensional Computing episodic memory system.
    
    Uses random projection to encode latent states into hypervectors,
    binds them with action tokens, and bundles episodes for retrieval.
    """

    def __init__(
        self,
        latent_dim: int,
        hv_dim: int = 10000,
        num_actions: int = 2,
        device: str = "cpu",
        seed: Optional[int] = None,
        multi_binary: bool = False,
        n_buttons: int = 7,
    ) -> None:
        """Initialize HDC memory.
        
        Args:
            latent_dim: Dimension of flattened latent grids
            hv_dim: Hypervector dimension
            num_actions: Number of possible actions (for discrete mode)
            device: Device for computations
            seed: Random seed for reproducibility
            multi_binary: Whether to use multi-binary action mode
            n_buttons: Number of buttons for multi-binary mode
        """
        self.latent_dim = latent_dim
        self.hv_dim = hv_dim
        self.num_actions = num_actions
        self.device = device
        self.multi_binary = multi_binary
        self.n_buttons = n_buttons
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        # Random projection matrix for latent states: R^{latent_dim x hv_dim}
        self.projection_matrix = torch.randn(
            latent_dim, hv_dim, device=device
        ) / np.sqrt(hv_dim)
        
        # Action codebook: bipolar vectors for each action
        self.action_codebook = self._generate_action_codebook()
        
        # Episode storage
        self.episode_bundles: List[MemoryBundle] = []
        self.episode_metadata: List[Dict] = []
        self.raw_action_sequences: List[List] = []  # Store raw actions for retrieval

    def _generate_action_codebook(self) -> torch.Tensor:
        """Generate bipolar action tokens.
        
        Returns:
            Action codebook of shape (num_actions/n_buttons, hv_dim)
        """
        if self.multi_binary:
            # For multi-binary: each button gets its own HV
            codebook = torch.randint(
                0, 2, (self.n_buttons, self.hv_dim), device=self.device
            ).float()
        else:
            # For discrete: traditional codebook
            codebook = torch.randint(
                0, 2, (self.num_actions, self.hv_dim), device=self.device
            ).float()
        
        codebook = 2 * codebook - 1  # Convert to bipolar {-1, +1}
        return codebook

    def encode_latent(self, latent: LatentGrid) -> HyperVector:
        """Encode latent grid to hypervector using random projection.
        
        Args:
            latent: Latent grid of shape (C, H, W)
            
        Returns:
            Hypervector encoding of the latent state
        """
        if isinstance(latent, torch.Tensor):
            lat = latent.to(self.device)
        else:
            lat = torch.tensor(latent, device=self.device)

        # Flatten latent grid
        flat_latent = lat.view(-1)
        
        # Pad or truncate to match expected dimension
        if flat_latent.numel() > self.latent_dim:
            flat_latent = flat_latent[:self.latent_dim]
        elif flat_latent.numel() < self.latent_dim:
            padding = torch.zeros(
                self.latent_dim - flat_latent.numel(), device=self.device
            )
            flat_latent = torch.cat([flat_latent, padding])

        # Project to hypervector space
        hv = torch.matmul(flat_latent, self.projection_matrix)
        
        # Binarize to bipolar representation
        hv_bipolar = torch.sign(hv)
        hv_bipolar[hv_bipolar == 0] = 1  # Handle zero case
        
        return HyperVector(hv_bipolar)

    def get_action_token(self, action: Union[Action, np.ndarray, List]) -> ActionToken:
        """Get hypervector token for action.
        
        Args:
            action: Action value (discrete or multi-binary)
            
        Returns:
            Action token hypervector
        """
        if self.multi_binary:
            # Action is multi-hot vector of shape (n_buttons,)
            if isinstance(action, (int, np.integer)):
                # Convert discrete to multi-hot for compatibility
                action_vec = torch.zeros(self.n_buttons, device=self.device)
                if action < self.n_buttons:
                    action_vec[action] = 1.0
            else:
                action_vec = torch.tensor(action, device=self.device, dtype=torch.float32)
            
            # Compose HV as sum of active button HVs
            active_buttons = action_vec > 0.5
            if active_buttons.any():
                a_hv = torch.sum(self.action_codebook[active_buttons], dim=0)
                a_hv = torch.sign(a_hv)
                a_hv[a_hv == 0] = 1  # Handle zeros
                return ActionToken(a_hv)
            else:
                return ActionToken(torch.ones(self.hv_dim, device=self.device))  # Neutral HV
        else:
            # Traditional discrete action
            if isinstance(action, torch.Tensor):
                if action.numel() == 1:
                    action_idx = int(action.item())
                else:
                    # Multi-element tensor, take first element
                    action_idx = int(action.flatten()[0].item())
            elif isinstance(action, (int, np.integer)):
                action_idx = int(action)
            elif isinstance(action, (np.ndarray, list)):
                # Handle arrays that might have ended up in discrete path
                action_array = np.array(action)
                if action_array.size == 1:
                    action_idx = int(action_array.item())
                else:
                    # Multi-element array, take first active button or 0
                    active_buttons = np.where(action_array > 0.5)[0]
                    action_idx = int(active_buttons[0]) if len(active_buttons) > 0 else 0
            else:
                # Try to convert to int, but handle failures gracefully
                try:
                    action_idx = int(action)
                except (ValueError, TypeError):
                    action_idx = 0  # Default fallback

            if action_idx >= self.num_actions:
                action_idx = action_idx % self.num_actions
                
            return ActionToken(self.action_codebook[action_idx])

    def bind(self, hv1: HyperVector, hv2: HyperVector) -> HyperVector:
        """Bind two hypervectors using element-wise multiplication.
        
        Args:
            hv1: First hypervector
            hv2: Second hypervector
            
        Returns:
            Bound hypervector
        """
        return HyperVector(hv1 * hv2)

    def bundle(self, hvs: List[HyperVector]) -> MemoryBundle:
        """Bundle hypervectors using element-wise addition and majority vote.
        
        Args:
            hvs: List of hypervectors to bundle
            
        Returns:
            Bundled memory representation
        """
        if not hvs:
            return MemoryBundle(torch.zeros(self.hv_dim, device=self.device))

        # Stack and sum
        stacked = torch.stack(hvs)
        summed = torch.sum(stacked, dim=0)
        
        # Majority vote to get bipolar result
        bundled = torch.sign(summed)
        bundled[bundled == 0] = 1  # Handle ties
        
        return MemoryBundle(bundled)

    def add_episode(
        self, 
        latents: List[LatentGrid], 
        actions: ActionSequence
    ) -> None:
        """Store an episode by encoding and bundling state-action pairs.
        
        Args:
            latents: Sequence of latent states
            actions: Sequence of actions taken
        """
        if len(latents) != len(actions):
            raise ValueError(
                f"Latents and actions must have same length: "
                f"{len(latents)} vs {len(actions)}"
            )

        # Encode state-action pairs
        bound_pairs = []
        for latent, action in zip(latents, actions):
            latent_hv = self.encode_latent(latent)
            action_token = self.get_action_token(action)
            bound_pair = self.bind(latent_hv, action_token)
            bound_pairs.append(bound_pair)

        # Bundle the episode
        episode_bundle = self.bundle(bound_pairs)
        
        # Store episode
        self.episode_bundles.append(episode_bundle)
        self.episode_metadata.append({
            "length": len(latents),
        })
        
        # Store raw actions for retrieval
        if self.multi_binary:
            # Convert actions to consistent format
            raw_actions = []
            for action in actions:
                if isinstance(action, (int, np.integer)):
                    # Convert discrete to multi-hot
                    action_vec = np.zeros(self.n_buttons, dtype=np.uint8)
                    if action < self.n_buttons:
                        action_vec[action] = 1
                    raw_actions.append(action_vec)
                else:
                    raw_actions.append(np.array(action, dtype=np.uint8))
            self.raw_action_sequences.append(raw_actions)
        else:
            self.raw_action_sequences.append([int(a) for a in actions])

    def cosine_similarity(self, hv1: HyperVector, hv2: HyperVector) -> float:
        """Compute cosine similarity between hypervectors.
        
        Args:
            hv1: First hypervector
            hv2: Second hypervector
            
        Returns:
            Cosine similarity score
        """
        return F.cosine_similarity(hv1.unsqueeze(0), hv2.unsqueeze(0)).item()

    def retrieve(
        self, 
        latent: LatentGrid, 
        horizon: int, 
        top_k: int = 5
    ) -> List[ActionSequence]:
        """Retrieve similar episodes based on current latent state.
        
        Args:
            latent: Current latent state for query
            horizon: Desired action sequence length
            top_k: Number of episodes to retrieve
            
        Returns:
            List of action sequences from most similar episodes
        """
        if not self.episode_bundles:
            return []

        # Encode query latent
        query_hv = self.encode_latent(latent)
        
        # Score episodes by similarity
        similarities = []
        for i, bundle in enumerate(self.episode_bundles):
            # Create a query bundle by binding with a neutral action
            # (average of all action tokens for neutrality)
            neutral_action = torch.mean(self.action_codebook, dim=0)
            query_bundle = self.bind(query_hv, HyperVector(neutral_action))
            
            similarity = self.cosine_similarity(query_bundle, HyperVector(bundle))
            similarities.append((similarity, i))

        # Sort by similarity and take top-k
        similarities.sort(reverse=True)
        top_episodes = similarities[:top_k]

        # Extract action sequences
        retrieved_sequences = []
        for similarity, episode_idx in top_episodes:
            raw_actions = self.raw_action_sequences[episode_idx]
            
            # Truncate or extend to match horizon
            if len(raw_actions) >= horizon:
                sequence = raw_actions[:horizon]
            else:
                # Repeat last action to reach horizon
                sequence = raw_actions + [raw_actions[-1]] * (
                    horizon - len(raw_actions)
                )
            
            retrieved_sequences.append(sequence)

        return retrieved_sequences

    def clear(self) -> None:
        """Clear all stored episodes."""
        self.episode_bundles.clear()
        self.episode_metadata.clear()
        self.raw_action_sequences.clear()

    def size(self) -> int:
        """Get number of stored episodes."""
        return len(self.episode_bundles)

    def get_memory_stats(self) -> Dict:
        """Get memory statistics.
        
        Returns:
            Dictionary with memory usage statistics
        """
        total_episodes = len(self.episode_bundles)
        if total_episodes == 0:
            return {
                "total_episodes": 0,
                "avg_episode_length": 0,
                "memory_size_mb": 0,
            }

        total_length = sum(meta["length"] for meta in self.episode_metadata)
        avg_length = total_length / total_episodes
        
        # Estimate memory usage
        bytes_per_hv = self.hv_dim * 4  # float32
        memory_bytes = len(self.episode_bundles) * bytes_per_hv
        memory_mb = memory_bytes / (1024 * 1024)

        return {
            "total_episodes": total_episodes,
            "avg_episode_length": avg_length,
            "memory_size_mb": memory_mb,
            "hv_dimension": self.hv_dim,
        }

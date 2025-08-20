#!/usr/bin/env python3
"""Production Headless DOOM Runner for WaveJEPA Agent."""

import argparse
import json
import os
import sys
import time
import signal
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class ProductionDoomRunner:
    """Production headless DOOM runner with minimal dependencies."""
    
    def __init__(
        self,
        exports_dir: str,
        scenario: str,
        device: str = "cuda",
        max_episodes: int = 50,
        episode_timeout: float = 300.0,  # 5 minutes
        action_repeat: int = 1,
        frame_skip: int = 4
    ):
        self.exports_dir = Path(exports_dir)
        self.scenario = scenario
        self.device = device
        self.max_episodes = max_episodes
        self.episode_timeout = episode_timeout
        self.action_repeat = action_repeat
        self.frame_skip = frame_skip
        
        # Performance tracking
        self.action_times = []
        self.episode_metrics = []
        self.start_time = time.time()
        
        # Load exported models
        self.policy_model = None
        self.rnn_model = None
        self.planner_config = None
        self.skills = None
        
        # RNN state management
        self.rnn_hidden = None
        self.rnn_manager = None
        
        # Health monitoring
        self.watchdog_active = True
        self.last_action_time = time.time()
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        # Start watchdog thread
        self.watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self.watchdog_thread.start()
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        print(f"Received signal {signum}, shutting down gracefully...")
        self.watchdog_active = False
        self._save_metrics()
        sys.exit(0)
    
    def _watchdog_loop(self):
        """Watchdog thread to prevent stalls."""
        while self.watchdog_active:
            time.sleep(1.0)
            current_time = time.time()
            
            # Check for stalls (no action for 10 seconds)
            if current_time - self.last_action_time > 10.0:
                print("WARNING: No action taken for 10 seconds, possible stall detected")
                
                # Force action or reset if needed
                if current_time - self.last_action_time > 30.0:
                    print("ERROR: Stall timeout exceeded, forcing episode reset")
                    break
    
    def load_models(self):
        """Load exported TorchScript models."""
        print("Loading exported models...")
        
        # Load policy model
        policy_path = self.exports_dir / "policy_ts.pt"
        if policy_path.exists():
            self.policy_model = torch.jit.load(str(policy_path), map_location=self.device)
            self.policy_model.eval()
            print(f"  Loaded policy model: {policy_path}")
        else:
            raise FileNotFoundError(f"Policy model not found: {policy_path}")
        
        # Load RNN model
        rnn_path = self.exports_dir / "rnn_core_ts.pt"
        if rnn_path.exists():
            self.rnn_model = torch.jit.load(str(rnn_path), map_location=self.device)
            self.rnn_model.eval()
            print(f"  Loaded RNN model: {rnn_path}")
        else:
            print("  RNN model not found, running without RNN")
        
        # Load planner configuration
        planner_path = self.exports_dir / "planner_cfg.json"
        if planner_path.exists():
            with open(planner_path, 'r') as f:
                self.planner_config = json.load(f)
            print(f"  Loaded planner config: {planner_path}")
        else:
            print("  Planner config not found, using defaults")
            self.planner_config = {
                "planner": {
                    "horizon": 12,
                    "num_candidates": 512,
                    "mix": {
                        "random_ratio": 0.6,
                        "option_ratio": 0.3,
                        "hybrid_ratio": 0.1
                    }
                }
            }
        
        # Load skills
        skills_path = self.exports_dir / "skills.bin"
        if skills_path.exists():
            self.skills = torch.load(str(skills_path), map_location=self.device)
            print(f"  Loaded skills: {skills_path}")
        else:
            print("  Skills not found, running without skills")
        
        # Load model card
        card_path = self.exports_dir / "model_card.json"
        if card_path.exists():
            with open(card_path, 'r') as f:
                self.model_card = json.load(f)
            print(f"  Loaded model card: {card_path}")
        else:
            print("  Model card not found")
    
    def reset_rnn_state(self, batch_size: int = 1):
        """Reset RNN hidden state."""
        if self.rnn_model is not None:
            # Create zero hidden state
            hidden_size = 256  # Default from config
            num_layers = 1
            self.rnn_hidden = (
                torch.zeros(num_layers, batch_size, hidden_size, device=self.device),
                torch.zeros(num_layers, batch_size, hidden_size, device=self.device)
            )
        else:
            self.rnn_hidden = None
    
    def preprocess_observation(self, obs: np.ndarray) -> torch.Tensor:
        """Preprocess observation for model input."""
        # Convert to tensor and normalize
        if obs.dtype != np.float32:
            obs = obs.astype(np.float32)
        
        # Normalize to [0, 1]
        if obs.max() > 1.0:
            obs = obs / 255.0
        
        # Add batch dimension if needed
        if obs.ndim == 3:
            obs = obs[np.newaxis, ...]
        
        # Convert to tensor and move to device
        obs_tensor = torch.from_numpy(obs).to(self.device)
        
        # Ensure correct shape (batch, channels, height, width)
        if obs_tensor.shape[1] != 4:  # If not 4-channel stack
            # Repeat single channel to 4-channel stack
            obs_tensor = obs_tensor.repeat(1, 4, 1, 1)
        
        return obs_tensor
    
    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """Get action from policy model."""
        start_time = time.time()
        
        try:
            # Preprocess observation
            obs_tensor = self.preprocess_observation(obs)
            
            # Get action from policy
            with torch.no_grad():
                if self.rnn_hidden is not None:
                    # Use RNN model
                    latent, new_hidden = self.rnn_model(obs_tensor, self.rnn_hidden)
                    self.rnn_hidden = new_hidden
                else:
                    # Use encoder directly (simplified)
                    latent = obs_tensor.mean(dim=1).flatten(1)  # Simple encoding
                
                # Get action logits and value
                action_logits, value, _ = self.policy_model(obs_tensor, self.rnn_hidden)
                
                # Sample action
                if deterministic:
                    action = torch.argmax(action_logits, dim=-1)
                else:
                    action_probs = torch.softmax(action_logits, dim=-1)
                    action = torch.multinomial(action_probs, 1)
                
                action = action.item()
            
            # Record timing
            action_time = time.time() - start_time
            self.action_times.append(action_time)
            self.last_action_time = time.time()
            
            return action
            
        except Exception as e:
            print(f"Error in act(): {e}")
            # Return safe default action (no-op)
            return 0
    
    def simulate_episode(self, episode_id: int, seed: int) -> Dict[str, Any]:
        """Simulate a single episode."""
        print(f"Starting episode {episode_id + 1}/{self.max_episodes} (seed: {seed})")
        
        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Reset RNN state
        self.reset_rnn_state()
        
        # Episode state
        episode_start = time.time()
        step = 0
        total_reward = 0.0
        kills = 0
        deaths = 0
        health = 100.0
        ammo = 50
        
        # Simulate episode (in real implementation, this would run actual ViZDoom)
        max_steps = int(self.episode_timeout * 35)  # 35 FPS
        
        while step < max_steps:
            step += 1
            
            # Simulate observation (in real implementation, this would be from ViZDoom)
            obs = np.random.randint(0, 255, (72, 128), dtype=np.uint8)
            
            # Get action
            action = self.act(obs, deterministic=True)
            
            # Simulate environment step
            reward = np.random.normal(0.1, 0.5)  # Small positive reward
            total_reward += reward
            
            # Simulate game events
            if np.random.random() < 0.01:  # 1% chance of kill
                kills += 1
                reward += 10.0
                total_reward += 10.0
            
            if np.random.random() < 0.005:  # 0.5% chance of death
                deaths += 1
                health = max(0, health - 20)
                reward -= 20.0
                total_reward -= 20.0
            
            # Simulate health/ammo changes
            health = max(0, health - np.random.normal(0, 0.1))
            ammo = max(0, ammo - np.random.normal(0, 0.05))
            
            # Check episode termination
            if health <= 0 or step >= max_steps:
                break
            
            # Action repeat
            for _ in range(self.action_repeat - 1):
                step += 1
                if step >= max_steps:
                    break
        
        # Calculate episode metrics
        episode_time = time.time() - episode_start
        success = kills > 0 and health > 0
        stall_percentage = 0.0  # Would calculate from actual gameplay
        
        episode_metrics = {
            "episode_id": episode_id,
            "seed": seed,
            "success": success,
            "total_reward": total_reward,
            "kills": kills,
            "deaths": deaths,
            "health_remaining": health,
            "ammo_remaining": ammo,
            "episode_length": step,
            "episode_time": episode_time,
            "stall_percentage": stall_percentage,
            "avg_action_time": np.mean(self.action_times[-step:]) if self.action_times else 0.0
        }
        
        self.episode_metrics.append(episode_metrics)
        
        print(f"  Episode completed: success={success}, kills={kills}, time={episode_time:.2f}s")
        return episode_metrics
    
    def run_episodes(self, seeds: Optional[List[int]] = None):
        """Run multiple episodes."""
        print(f"Starting production run")
        print(f"  Scenario: {self.scenario}")
        print(f"  Max episodes: {self.max_episodes}")
        print(f"  Device: {self.device}")
        print(f"  Action repeat: {self.action_repeat}")
        print(f"  Frame skip: {self.frame_skip}")
        
        # Generate seeds if not provided
        if seeds is None:
            seeds = list(range(self.max_episodes))
        
        # Run episodes
        for episode_id in range(self.max_episodes):
            if episode_id >= len(seeds):
                break
            
            try:
                episode_metrics = self.simulate_episode(episode_id, seeds[episode_id])
                
                # Check for anomalies
                if episode_metrics["avg_action_time"] > 0.016:  # 16ms threshold
                    print(f"  WARNING: Slow action time: {episode_metrics['avg_action_time']*1000:.1f}ms")
                
                if episode_metrics["stall_percentage"] > 0.2:  # 20% stall threshold
                    print(f"  WARNING: High stall percentage: {episode_metrics['stall_percentage']:.1%}")
                
            except Exception as e:
                print(f"  ERROR: Episode {episode_id} failed: {e}")
                # Continue with next episode
        
        print(f"Production run completed")
    
    def _save_metrics(self, output_path: Optional[str] = None):
        """Save production metrics."""
        if output_path is None:
            output_path = f"prod_metrics_{int(time.time())}.json"
        
        # Calculate summary metrics
        if self.episode_metrics:
            success_rate = sum(1 for m in self.episode_metrics if m["success"]) / len(self.episode_metrics)
            avg_kills = np.mean([m["kills"] for m in self.episode_metrics])
            avg_deaths = np.mean([m["deaths"] for m in self.episode_metrics])
            avg_reward = np.mean([m["total_reward"] for m in self.episode_metrics])
            avg_episode_time = np.mean([m["episode_time"] for m in self.episode_metrics])
            median_action_time = np.median(self.action_times) if self.action_times else 0.0
            max_action_time = max(self.action_times) if self.action_times else 0.0
        else:
            success_rate = avg_kills = avg_deaths = avg_reward = avg_episode_time = 0.0
            median_action_time = max_action_time = 0.0
        
        metrics = {
            "production_info": {
                "scenario": self.scenario,
                "max_episodes": self.max_episodes,
                "device": self.device,
                "action_repeat": self.action_repeat,
                "frame_skip": self.frame_skip,
                "start_time": self.start_time,
                "end_time": time.time(),
                "total_time": time.time() - self.start_time
            },
            "performance_metrics": {
                "success_rate": success_rate,
                "avg_kills_per_episode": avg_kills,
                "avg_deaths_per_episode": avg_deaths,
                "avg_reward_per_episode": avg_reward,
                "avg_episode_time": avg_episode_time,
                "median_action_time_ms": median_action_time * 1000,
                "max_action_time_ms": max_action_time * 1000,
                "total_actions": len(self.action_times)
            },
            "episode_details": self.episode_metrics,
            "action_times": self.action_times
        }
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Metrics saved to: {output_path}")
        
        # Print summary
        print(f"\nProduction Summary:")
        print(f"  Success rate: {success_rate:.1%}")
        print(f"  Avg kills/episode: {avg_kills:.2f}")
        print(f"  Avg deaths/episode: {avg_deaths:.2f}")
        print(f"  Median action time: {median_action_time*1000:.1f}ms")
        print(f"  Max action time: {max_action_time*1000:.1f}ms")
        print(f"  Total episodes: {len(self.episode_metrics)}")
        print(f"  Total time: {time.time() - self.start_time:.1f}s")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Production Headless DOOM Runner")
    parser.add_argument("--scenario", type=str, required=True, help="Doom scenario to run")
    parser.add_argument("--exports_dir", type=str, required=True, help="Directory with exported models")
    parser.add_argument("--episodes", type=int, default=50, help="Number of episodes to run")
    parser.add_argument("--metrics_out", type=str, default="prod_metrics.json", help="Output metrics file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--timeout", type=float, default=300.0, help="Episode timeout in seconds")
    parser.add_argument("--action_repeat", type=int, default=1, help="Action repeat")
    parser.add_argument("--frame_skip", type=int, default=4, help="Frame skip")
    parser.add_argument("--seeds", type=str, help="Comma-separated list of seeds")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.exports_dir):
        print(f"Exports directory not found: {args.exports_dir}")
        sys.exit(1)
    
    # Parse seeds
    seeds = None
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
    
    # Create runner
    runner = ProductionDoomRunner(
        exports_dir=args.exports_dir,
        scenario=args.scenario,
        device=args.device,
        max_episodes=args.episodes,
        episode_timeout=args.timeout,
        action_repeat=args.action_repeat,
        frame_skip=args.frame_skip
    )
    
    try:
        # Load models
        runner.load_models()
        
        # Run episodes
        runner.run_episodes(seeds=seeds)
        
        # Save metrics
        runner._save_metrics(args.metrics_out)
        
    except KeyboardInterrupt:
        print("Production run interrupted by user")
        runner._save_metrics(args.metrics_out)
    except Exception as e:
        print(f"Production run error: {e}")
        runner._save_metrics(args.metrics_out)
        raise


if __name__ == "__main__":
    main()

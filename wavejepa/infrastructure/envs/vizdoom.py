"""ViZDoom environment wrapper for WaveJEPA."""

import os
import logging
from typing import Dict, Any, Optional, Tuple, Union

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import vizdoom as vzd
    VIZDOOM_AVAILABLE = True
except ImportError:
    VIZDOOM_AVAILABLE = False
    vzd = None

logger = logging.getLogger(__name__)


class VizDoomEnv(gym.Env):
    """ViZDoom environment implementing Gymnasium API."""

    def __init__(
        self,
        scenario: str = "basic.wad",
        resolution: Tuple[int, int] = (128, 128),
        frame_skip: int = 4,
        grayscale: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize ViZDoom environment.
        
        Args:
            scenario: VizDoom scenario file name
            resolution: Screen resolution (height, width)
            frame_skip: Number of frames to skip between actions
            grayscale: Whether to use grayscale rendering
            seed: Random seed
        """
        if not VIZDOOM_AVAILABLE:
            raise ImportError(
                "vizdoom is not installed. Please install it with: pip install vizdoom"
            )

        super().__init__()
        
        self.scenario = scenario
        self.resolution = resolution
        self.frame_skip = frame_skip
        self.grayscale = grayscale
        self._seed = seed
        
        # Initialize ViZDoom game
        self.game = vzd.DoomGame()
        self._setup_game()
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(3)  # LEFT, RIGHT, ATTACK
        
        if grayscale:
            obs_shape = (resolution[0], resolution[1])
        else:
            obs_shape = (resolution[0], resolution[1], 3)
            
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )
        
        # Multi-binary action mapping for DOOM buttons
        self.doom_buttons = [
            "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", 
            "TURN_LEFT", "TURN_RIGHT", "ATTACK"
        ]
        
        # For backward compatibility, keep discrete actions mapping
        self.discrete_actions = [
            [1, 0, 0],  # LEFT
            [0, 1, 0],  # RIGHT  
            [0, 0, 1],  # ATTACK
        ]
        
        # State tracking
        self.previous_health = 100.0
        self.previous_ammo = 50.0
        self.previous_frame = None
        
        logger.info(
            f"VizDoomEnv initialized: scenario={scenario}, "
            f"resolution={resolution}, frame_skip={frame_skip}, "
            f"grayscale={grayscale}"
        )

    def _get_vizdoom_resolution(self, width: int, height: int) -> Any:
        """Map requested resolution to available ViZDoom resolution."""
        # Map of (width, height) to ViZDoom resolution constants
        resolution_map = {
            (160, 120): vzd.ScreenResolution.RES_160X120,
            (200, 125): vzd.ScreenResolution.RES_200X125,
            (200, 150): vzd.ScreenResolution.RES_200X150,
            (256, 144): vzd.ScreenResolution.RES_256X144,
            (256, 160): vzd.ScreenResolution.RES_256X160,
            (256, 192): vzd.ScreenResolution.RES_256X192,
            (320, 180): vzd.ScreenResolution.RES_320X180,
            (320, 200): vzd.ScreenResolution.RES_320X200,
            (320, 240): vzd.ScreenResolution.RES_320X240,
            (320, 256): vzd.ScreenResolution.RES_320X256,
            (400, 225): vzd.ScreenResolution.RES_400X225,
            (400, 250): vzd.ScreenResolution.RES_400X250,
            (400, 300): vzd.ScreenResolution.RES_400X300,
            (512, 288): vzd.ScreenResolution.RES_512X288,
            (512, 320): vzd.ScreenResolution.RES_512X320,
            (512, 384): vzd.ScreenResolution.RES_512X384,
            (640, 360): vzd.ScreenResolution.RES_640X360,
            (640, 400): vzd.ScreenResolution.RES_640X400,
            (640, 480): vzd.ScreenResolution.RES_640X480,
            (800, 450): vzd.ScreenResolution.RES_800X450,
            (800, 500): vzd.ScreenResolution.RES_800X500,
            (800, 600): vzd.ScreenResolution.RES_800X600,
            (1024, 576): vzd.ScreenResolution.RES_1024X576,
            (1024, 640): vzd.ScreenResolution.RES_1024X640,
            (1024, 768): vzd.ScreenResolution.RES_1024X768,
        }
        
        # Direct match
        if (width, height) in resolution_map:
            return resolution_map[(width, height)]
        
        # Find closest resolution by total pixel count
        target_pixels = width * height
        best_match = None
        min_diff = float('inf')
        
        for (w, h), res in resolution_map.items():
            pixels = w * h
            diff = abs(pixels - target_pixels)
            if diff < min_diff:
                min_diff = diff
                best_match = res
        
        logger.warning(
            f"Requested resolution {width}x{height} not available. "
            f"Using closest match with {min_diff} pixel difference."
        )
        
        return best_match

    def _setup_game(self) -> None:
        """Configure the ViZDoom game."""
        # Load scenario - convert .wad to .cfg if needed
        if self.scenario.endswith('.wad'):
            config_scenario = self.scenario.replace('.wad', '.cfg')
        elif self.scenario.endswith('.cfg'):
            config_scenario = self.scenario
        else:
            # Assume it's a scenario name without extension
            config_scenario = f"{self.scenario}.cfg"
        
        scenario_path = os.path.join(vzd.scenarios_path, config_scenario)
        if not os.path.exists(scenario_path):
            raise FileNotFoundError(f"Configuration file not found: {scenario_path}")
        
        self.game.load_config(scenario_path)
        
        # Set resolution
        width, height = self.resolution
        vizdoom_resolution = self._get_vizdoom_resolution(width, height)
        self.game.set_screen_resolution(vizdoom_resolution)
        
        # Set screen format
        if self.grayscale:
            self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        else:
            self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        
        # Enable necessary game variables
        self.game.add_available_game_variable(vzd.GameVariable.HEALTH)
        self.game.add_available_game_variable(vzd.GameVariable.AMMO2)
        
        # Set other settings (scenario path and map are already set by config file)
        self.game.set_episode_timeout(2100)  # 35 fps * 60 seconds
        
        # Set random seed
        if self._seed is not None:
            self.game.set_seed(self._seed)
        
        # Initialize game
        self.game.init()
        
        logger.debug("ViZDoom game configured and initialized")

    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and return initial observation.
        
        Args:
            seed: Random seed
            options: Additional options (unused)
            
        Returns:
            Tuple of (initial_observation, info)
        """
        if seed is not None:
            self._seed = seed
            self.game.set_seed(seed)
            
        self.game.new_episode()
        
        # Get initial state
        state = self.game.get_state()
        if state is None:
            raise RuntimeError("Failed to get initial game state")
            
        # Process initial observation
        frame = self._process_frame(state.screen_buffer)
        self.previous_frame = frame.copy()
        
        # Initialize tracking variables
        variables = state.game_variables
        self.previous_health = variables[0] if len(variables) > 0 else 100.0
        self.previous_ammo = variables[1] if len(variables) > 1 else 50.0
        
        info = {
            "health": self.previous_health,
            "ammo": self.previous_ammo,
            "damage_taken": 0.0,
            "ammo_used": 0.0,
            "frame_delta": 0.0,
        }
        
        logger.debug(f"Environment reset: health={info['health']}, ammo={info['ammo']}")
        
        return frame, info

    def step(self, action: Union[int, np.ndarray, list]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take environment step with support for both discrete and multi-binary actions.
        
        Args:
            action: Action to take - can be:
                    - int: discrete action (0=LEFT, 1=RIGHT, 2=ATTACK) 
                    - array/list: multi-binary action vector of length len(doom_buttons)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Convert action to ViZDoom format
        if isinstance(action, (int, np.integer)):
            # Discrete action - use legacy mapping
            action_int = int(action)
            if not 0 <= action_int < len(self.discrete_actions):
                raise ValueError(f"Invalid discrete action: {action_int}, must be in [0, {len(self.discrete_actions)-1}]")
            doom_action = self.discrete_actions[action_int]
        elif isinstance(action, (np.ndarray, list)):
            # Multi-binary action
            action_array = np.array(action, dtype=int)
            if len(action_array) != len(self.doom_buttons):
                # Try to handle shorter arrays by padding with zeros
                if len(action_array) < len(self.doom_buttons):
                    padded_action = np.zeros(len(self.doom_buttons), dtype=int)
                    padded_action[:len(action_array)] = action_array
                    action_array = padded_action
                else:
                    # Truncate if too long
                    action_array = action_array[:len(self.doom_buttons)]
            
            # Convert multi-binary to ViZDoom action format
            # For now, map to the basic 3-action space (LEFT, RIGHT, ATTACK)
            doom_action = [0, 0, 0]  # [MOVE_LEFT, MOVE_RIGHT, ATTACK]
            
            if len(action_array) >= 1 and action_array[0]:  # MOVE_LEFT
                doom_action[0] = 1
            if len(action_array) >= 2 and action_array[1]:  # MOVE_RIGHT  
                doom_action[1] = 1
            if len(action_array) >= 7 and action_array[6]:  # ATTACK
                doom_action[2] = 1
            
            # Handle mutual exclusions (LEFT vs RIGHT)
            if doom_action[0] and doom_action[1]:
                # Both left and right pressed, keep only one randomly
                doom_action[0] = 1
                doom_action[1] = 0
        else:
            raise TypeError(f"Invalid action type: {type(action)}")
        
        # Execute action with frame skipping
        total_reward = 0.0
        for _ in range(self.frame_skip):
            reward = self.game.make_action(doom_action)
            total_reward += reward
            
            if self.game.is_episode_finished():
                break
        
        # Check if episode is finished
        if self.game.is_episode_finished():
            # Create a black frame for terminated episode
            if self.grayscale:
                frame = np.zeros(self.resolution, dtype=np.uint8)
            else:
                frame = np.zeros((*self.resolution, 3), dtype=np.uint8)
                
            info = {
                "health": 0.0,
                "ammo": 0.0,
                "damage_taken": 0.0,
                "ammo_used": 0.0,
                "frame_delta": 0.0,
            }
            
            terminated = True
            truncated = False
            
        else:
            # Get current state
            state = self.game.get_state()
            if state is None:
                raise RuntimeError("Failed to get game state")
                
            # Process frame
            frame = self._process_frame(state.screen_buffer)
            
            # Calculate frame difference
            frame_delta = self._calculate_frame_delta(frame, self.previous_frame)
            
            # Get game variables
            variables = state.game_variables
            current_health = variables[0] if len(variables) > 0 else 0.0
            current_ammo = variables[1] if len(variables) > 1 else 0.0
            
            # Calculate changes
            damage_taken = max(0.0, self.previous_health - current_health)
            ammo_used = max(0.0, self.previous_ammo - current_ammo)
            
            info = {
                "health": current_health,
                "ammo": current_ammo,
                "damage_taken": damage_taken,
                "ammo_used": ammo_used,
                "frame_delta": frame_delta,
            }
            
            # Update tracking variables
            self.previous_health = current_health
            self.previous_ammo = current_ammo
            self.previous_frame = frame.copy()
            
            terminated = False
            truncated = False
        
        logger.debug(
            f"Step: action={action}, reward={total_reward:.2f}, "
            f"health={info['health']}, ammo={info['ammo']}, "
            f"terminated={terminated}"
        )
        
        return frame, total_reward, terminated, truncated, info

    def _process_frame(self, screen_buffer: np.ndarray) -> np.ndarray:
        """Process raw screen buffer into observation.
        
        Args:
            screen_buffer: Raw screen buffer from ViZDoom
            
        Returns:
            Processed frame as observation
        """
        if screen_buffer is None:
            if self.grayscale:
                return np.zeros(self.resolution, dtype=np.uint8)
            else:
                return np.zeros((*self.resolution, 3), dtype=np.uint8)
        
        # Convert to numpy array
        frame = np.array(screen_buffer, dtype=np.uint8)
        
        # Handle different formats
        if self.grayscale:
            if frame.ndim == 3:
                frame = frame.mean(axis=2).astype(np.uint8)
            # Ensure correct shape
            if frame.shape != self.resolution:
                # Simple resize using numpy (avoiding OpenCV dependency)
                frame = self._resize_frame(frame, self.resolution)
        else:
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=2)
            elif frame.ndim == 3 and frame.shape[2] != 3:
                frame = frame[:, :, :3]
            
            # Ensure correct shape
            if frame.shape[:2] != self.resolution:
                frame = self._resize_frame(frame, (*self.resolution, 3))
        
        return frame

    def _resize_frame(self, frame: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        """Simple frame resizing using numpy operations.
        
        Args:
            frame: Input frame
            target_shape: Target shape
            
        Returns:
            Resized frame
        """
        # Simple nearest-neighbor interpolation using numpy
        if len(target_shape) == 2:  # Grayscale
            h_new, w_new = target_shape
            h_old, w_old = frame.shape
            
            # Create index arrays
            h_indices = np.linspace(0, h_old - 1, h_new).astype(int)
            w_indices = np.linspace(0, w_old - 1, w_new).astype(int)
            
            # Use advanced indexing
            resized = frame[np.ix_(h_indices, w_indices)]
            
        else:  # RGB
            h_new, w_new, c = target_shape
            h_old, w_old = frame.shape[:2]
            
            h_indices = np.linspace(0, h_old - 1, h_new).astype(int)
            w_indices = np.linspace(0, w_old - 1, w_new).astype(int)
            
            if frame.ndim == 3:
                resized = frame[np.ix_(h_indices, w_indices, range(frame.shape[2]))]
            else:
                resized = frame[np.ix_(h_indices, w_indices)]
                
        return resized.astype(np.uint8)

    def _calculate_frame_delta(self, current_frame: np.ndarray, previous_frame: Optional[np.ndarray]) -> float:
        """Calculate mean absolute difference between frames.
        
        Args:
            current_frame: Current frame
            previous_frame: Previous frame (can be None)
            
        Returns:
            Mean absolute difference normalized to [0, 1]
        """
        if previous_frame is None:
            return 0.0
        
        # Calculate mean absolute difference
        diff = np.abs(current_frame.astype(float) - previous_frame.astype(float))
        mean_diff = np.mean(diff)
        
        # Normalize to [0, 1]
        return mean_diff / 255.0

    def render(self, mode: str = "rgb_array") -> Optional[np.ndarray]:
        """Render the environment.
        
        Args:
            mode: Render mode
            
        Returns:
            Rendered frame if mode is 'rgb_array', None otherwise
        """
        if mode == "rgb_array":
            state = self.game.get_state()
            if state is None:
                return None
            return self._process_frame(state.screen_buffer)
        return None

    def close(self) -> None:
        """Close the environment and cleanup resources."""
        if hasattr(self, 'game') and self.game is not None:
            self.game.close()
            logger.debug("VizDoom environment closed")

    def seed(self, seed: int) -> None:
        """Set random seed for reproducibility.
        
        Args:
            seed: Random seed
        """
        self._seed = seed
        if hasattr(self, 'game') and self.game is not None:
            self.game.set_seed(seed)


def create_vizdoom_env(
    scenario: str = "basic.wad",
    resolution: Tuple[int, int] = (128, 128),
    frame_skip: int = 4,
    grayscale: bool = True,
    seed: Optional[int] = None,
) -> VizDoomEnv:
    """Factory function to create VizDoom environment.
    
    Args:
        scenario: VizDoom scenario file name
        resolution: Screen resolution (height, width)
        frame_skip: Number of frames to skip between actions
        grayscale: Whether to use grayscale rendering
        seed: Random seed
        
    Returns:
        Configured VizDoom environment
    """
    return VizDoomEnv(
        scenario=scenario,
        resolution=resolution,
        frame_skip=frame_skip,
        grayscale=grayscale,
        seed=seed,
    )

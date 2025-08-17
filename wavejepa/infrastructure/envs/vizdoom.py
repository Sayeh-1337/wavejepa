"""ViZDoom environment wrapper for WaveJEPA."""

import os
import logging
from typing import Dict, Any, Optional, Tuple, Union, List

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


# Scenario configurations with default button sets and parameters
SCENARIO_CONFIGS = {
    "basic": {
        "wad": "basic.wad",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
        "ic_preset": "basic"
    },
    "deadly_corridor": {
        "wad": "deadly_corridor.wad", 
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "deadly_corridor"
    },
    "defend_center": {
        "wad": "defend_center.wad",
        "buttons": ["TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "defend_center"
    },
    "defend_the_line": {
        "wad": "defend_the_line.wad",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "defend_the_line"
    },
    "health_gathering": {
        "wad": "health_gathering.wad",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
        "ic_preset": "health_gathering"
    },
    "my_way_home": {
        "wad": "my_way_home.wad",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
        "ic_preset": "my_way_home"
    },
    "take_cover": {
        "wad": "take_cover.wad",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD"],
        "ic_preset": "take_cover"
    }
}

# Button mutual exclusions (cannot be pressed simultaneously)
BUTTON_EXCLUSIONS = [
    ["MOVE_LEFT", "MOVE_RIGHT"],
    ["MOVE_FORWARD", "MOVE_BACKWARD"], 
    ["TURN_LEFT", "TURN_RIGHT"]
]


class ActionSpaceAdapter:
    """Adapter for multi-binary action spaces with mutual exclusions."""
    
    def __init__(self, buttons: List[str]):
        self.buttons = buttons
        self.n_buttons = len(buttons)
        self.button_to_index = {btn: i for i, btn in enumerate(buttons)}
        
        # Build exclusion masks
        self.exclusion_groups = []
        for exclusion_group in BUTTON_EXCLUSIONS:
            indices = []
            for btn in exclusion_group:
                if btn in self.button_to_index:
                    indices.append(self.button_to_index[btn])
            if len(indices) > 1:
                self.exclusion_groups.append(indices)
    
    def sample_valid_action(self) -> np.ndarray:
        """Sample a valid multi-binary action respecting exclusions."""
        action = np.zeros(self.n_buttons, dtype=np.int32)
        
        # Randomly activate buttons with exclusion constraints
        for i in range(self.n_buttons):
            if np.random.random() < 0.3:  # 30% chance to press each button
                # Check if this button conflicts with already pressed buttons
                can_press = True
                for exclusion_group in self.exclusion_groups:
                    if i in exclusion_group:
                        # Check if any other button in this group is already pressed
                        for j in exclusion_group:
                            if j != i and action[j] == 1:
                                can_press = False
                                break
                        break
                
                if can_press:
                    action[i] = 1
        
        return action
    
    def enforce_exclusions(self, action: np.ndarray) -> np.ndarray:
        """Enforce mutual exclusions on an action vector."""
        action = action.copy()
        
        for exclusion_group in self.exclusion_groups:
            # If multiple buttons in exclusion group are pressed, keep only the first one
            pressed_indices = [i for i in exclusion_group if action[i] == 1]
            if len(pressed_indices) > 1:
                for i in pressed_indices[1:]:
                    action[i] = 0
        
        return action


class VizDoomEnv(gym.Env):
    """ViZDoom environment implementing Gymnasium API with multi-binary actions."""

    def __init__(
        self,
        scenario: str = "basic",
        wad_path: Optional[str] = None,
        resolution: int = 128,
        frame_skip: int = 4,
        grayscale: bool = True,
        buttons: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize ViZDoom environment.
        
        Args:
            scenario: VizDoom scenario name (one of SCENARIO_CONFIGS keys)
            wad_path: Custom WAD file path (overrides scenario)
            resolution: Screen resolution (square)
            frame_skip: Number of frames to skip between actions
            grayscale: Whether to use grayscale rendering
            buttons: Custom button list (overrides scenario defaults)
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
        
        # Get scenario configuration
        if scenario in SCENARIO_CONFIGS:
            config = SCENARIO_CONFIGS[scenario]
            self.wad_path = wad_path or config["wad"]
            self.buttons = buttons or config["buttons"]
            self.ic_preset = config["ic_preset"]
        else:
            self.wad_path = wad_path or f"{scenario}.wad"
            self.buttons = buttons or ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
            self.ic_preset = "basic"
        
        # Initialize action space adapter
        self.action_adapter = ActionSpaceAdapter(self.buttons)
        
        # Initialize ViZDoom game
        self.game = vzd.DoomGame()
        self._setup_game()
        
        # Define action and observation spaces
        # Multi-binary action space: one bit per button
        self.action_space = spaces.MultiBinary(len(self.buttons))
        
        if grayscale:
            obs_shape = (resolution, resolution)
        else:
            obs_shape = (resolution, resolution, 3)
            
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )
        
        # Map buttons to ViZDoom button constants
        self.button_map = self._create_button_map()
        
        # State tracking for info
        self.previous_health = 100.0
        self.previous_ammo = 50.0
        self.previous_frame = None
        self.episode_step = 0
        
        logger.info(
            f"VizDoomEnv initialized: scenario={scenario}, "
            f"resolution={resolution}, frame_skip={frame_skip}, "
            f"buttons={self.buttons}"
        )

    def _create_button_map(self) -> Dict[str, Any]:
        """Create mapping from button names to ViZDoom button constants."""
        button_mapping = {
            "MOVE_LEFT": vzd.Button.MOVE_LEFT,
            "MOVE_RIGHT": vzd.Button.MOVE_RIGHT,
            "MOVE_FORWARD": vzd.Button.MOVE_FORWARD,
            "MOVE_BACKWARD": vzd.Button.MOVE_BACKWARD,
            "TURN_LEFT": vzd.Button.TURN_LEFT,
            "TURN_RIGHT": vzd.Button.TURN_RIGHT,
            "ATTACK": vzd.Button.ATTACK,
            "USE": vzd.Button.USE,
        }
        
        return {btn: button_mapping[btn] for btn in self.buttons if btn in button_mapping}

    def _get_vizdoom_resolution(self, size: int) -> Any:
        """Map requested resolution to available ViZDoom resolution."""
        # Map resolution to ViZDoom resolution constants
        resolution_map = {
            160: vzd.ScreenResolution.RES_160X120,
            200: vzd.ScreenResolution.RES_200X125,
            256: vzd.ScreenResolution.RES_256X192,
            320: vzd.ScreenResolution.RES_320X240,
            400: vzd.ScreenResolution.RES_400X300,
            512: vzd.ScreenResolution.RES_512X384,
            640: vzd.ScreenResolution.RES_640X480,
            800: vzd.ScreenResolution.RES_800X600,
            1024: vzd.ScreenResolution.RES_1024X768,
            1280: vzd.ScreenResolution.RES_1280X960,
            1400: vzd.ScreenResolution.RES_1400X1050,
            1600: vzd.ScreenResolution.RES_1600X1200,
        }
        
        # Find closest available resolution
        available_sizes = list(resolution_map.keys())
        closest_size = min(available_sizes, key=lambda x: abs(x - size))
        return resolution_map[closest_size]

    def _setup_game(self) -> None:
        """Setup ViZDoom game configuration."""
        # Set configuration file path
        if os.path.isabs(self.wad_path):
            config_path = self.wad_path
        else:
            # Try to find in ViZDoom scenarios
            scenarios_path = vzd.scenarios_path
            config_path = os.path.join(scenarios_path, self.wad_path)
            if not os.path.exists(config_path):
                # Fall back to local path
                config_path = self.wad_path

        self.game.load_config(config_path)
        
        # Set screen resolution and format
        doom_resolution = self._get_vizdoom_resolution(self.resolution)
        self.game.set_screen_resolution(doom_resolution)
        
        if self.grayscale:
            self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        else:
            self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        
        # Set available buttons
        self.game.clear_available_buttons()
        for button_name in self.buttons:
            if button_name in self.button_map:
                self.game.add_available_button(self.button_map[button_name])
        
        # Enable game variables for monitoring
        self.game.add_available_game_variable(vzd.GameVariable.HEALTH)
        self.game.add_available_game_variable(vzd.GameVariable.AMMO2)  # Current weapon ammo
        
        # Set other game settings
        self.game.set_window_visible(False)
        self.game.set_sound_enabled(False)
        
        if self._seed is not None:
            self.game.set_seed(self._seed)
        
        # Initialize game
        self.game.init()

    def _preprocess_observation(self, screen_buffer: np.ndarray) -> np.ndarray:
        """Preprocess screen buffer to target resolution."""
        if screen_buffer is None:
            # Return black screen if no buffer
            if self.grayscale:
                return np.zeros((self.resolution, self.resolution), dtype=np.uint8)
            else:
                return np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        
        # ViZDoom returns (H, W) for grayscale, (H, W, C) for RGB
        if self.grayscale:
            obs = screen_buffer
        else:
            obs = screen_buffer
        
        # Resize to target resolution if needed
        if obs.shape[0] != self.resolution or obs.shape[1] != self.resolution:
            import cv2
            if self.grayscale:
                obs = cv2.resize(obs, (self.resolution, self.resolution))
            else:
                obs = cv2.resize(obs, (self.resolution, self.resolution))
        
        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Get environment info including health, ammo, damage tracking."""
        if not self.game.is_episode_finished():
            current_health = self.game.get_game_variable(vzd.GameVariable.HEALTH)
            current_ammo = self.game.get_game_variable(vzd.GameVariable.AMMO2)
        else:
            current_health = 0.0
            current_ammo = 0.0
        
        # Calculate changes
        health_delta = current_health - self.previous_health
        ammo_delta = self.previous_ammo - current_ammo  # Positive when ammo used
        damage_taken = max(0, -health_delta)
        ammo_used = max(0, ammo_delta)
        
        # Frame change detection for stagnation
        current_frame = self.game.get_state().screen_buffer if not self.game.is_episode_finished() else None
        frame_delta = 0.0
        if self.previous_frame is not None and current_frame is not None:
            # Compute normalized frame difference
            diff = np.abs(current_frame.astype(np.float32) - self.previous_frame.astype(np.float32))
            frame_delta = np.mean(diff) / 255.0
        
        info = {
            "health": current_health,
            "prev_health": self.previous_health,
            "ammo": current_ammo,
            "prev_ammo": self.previous_ammo,
            "damage_taken": damage_taken,
            "ammo_used": ammo_used,
            "frame_delta": frame_delta,
            "episode_step": self.episode_step,
            "ic_preset": self.ic_preset,
        }
        
        # Update previous values
        self.previous_health = current_health
        self.previous_ammo = current_ammo
        if current_frame is not None:
            self.previous_frame = current_frame.copy()
        
        return info

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        if seed is not None:
            self._seed = seed
            self.game.set_seed(seed)
        
        # Start new episode
        self.game.new_episode()
        
        # Reset state tracking
        self.episode_step = 0
        self.previous_health = self.game.get_game_variable(vzd.GameVariable.HEALTH)
        self.previous_ammo = self.game.get_game_variable(vzd.GameVariable.AMMO2)
        self.previous_frame = self.game.get_state().screen_buffer.copy()
        
        # Get initial observation
        obs = self._preprocess_observation(self.game.get_state().screen_buffer)
        info = self._get_info()
        
        return obs, info

    def step(self, action: Union[np.ndarray, int]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute action and return next state."""
        self.episode_step += 1
        
        # Convert action to multi-binary if needed (for backward compatibility)
        if isinstance(action, int):
            # Convert discrete action to multi-binary
            multi_action = np.zeros(len(self.buttons), dtype=np.int32)
            if action < len(self.buttons):
                multi_action[action] = 1
        else:
            multi_action = np.array(action, dtype=np.int32)
        
        # Enforce mutual exclusions
        multi_action = self.action_adapter.enforce_exclusions(multi_action)
        
        # Convert to ViZDoom action format (list of button presses)
        doom_action = multi_action.tolist()
        
        # Execute action with frame skipping
        reward = self.game.make_action(doom_action, self.frame_skip)
        
        # Check if episode is finished
        done = self.game.is_episode_finished()
        truncated = False  # ViZDoom handles its own episode termination
        
        # Get observation and info
        if not done:
            obs = self._preprocess_observation(self.game.get_state().screen_buffer)
        else:
            # Return black screen if episode finished
            if self.grayscale:
                obs = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
            else:
                obs = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        
        info = self._get_info()
        
        return obs, reward, done, truncated, info

    def render(self, mode: str = "rgb_array") -> Optional[np.ndarray]:
        """Render environment state."""
        if mode == "rgb_array":
            if not self.game.is_episode_finished():
                screen = self.game.get_state().screen_buffer
                if screen is not None:
                    if self.grayscale:
                        # Convert grayscale to RGB for rendering
                        screen = np.stack([screen, screen, screen], axis=-1)
                    return screen
            # Return black screen if no state available
            return np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        else:
            raise NotImplementedError(f"Render mode '{mode}' not supported")

    def close(self) -> None:
        """Close environment and cleanup resources."""
        if hasattr(self, 'game'):
            self.game.close()
        
    def get_ic_preset(self) -> str:
        """Get the intrinsic cost preset for this scenario."""
        return self.ic_preset
    
    def get_buttons(self) -> List[str]:
        """Get the list of available buttons."""
        return self.buttons.copy()
    
    def sample_action(self) -> np.ndarray:
        """Sample a valid action respecting mutual exclusions."""
        return self.action_adapter.sample_valid_action()


def create_vizdoom_env(
    scenario: str = "basic",
    resolution: int = 128,
    frame_skip: int = 4,
    **kwargs
) -> VizDoomEnv:
    """Factory function to create ViZDoom environment."""
    return VizDoomEnv(
        scenario=scenario,
        resolution=resolution,
        frame_skip=frame_skip,
        **kwargs
    )

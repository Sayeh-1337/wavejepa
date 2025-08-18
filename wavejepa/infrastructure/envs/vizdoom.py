"""ViZDoom environment wrapper for WaveJEPA."""

import os
import json
import logging
from typing import Dict, Any, Optional, Tuple, Union, List, Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import vizdoom as vzd
    VIZDOOM_AVAILABLE = True
except ImportError:
    VIZDOOM_AVAILABLE = False
    vzd = None

from wavejepa.domain.interfaces import DomainEvent, EnemySpotted, EnemyKilled, TookDamage, AmmoLow, HealthLow, WaypointReached, KeyItemPicked, ScenarioCompleted

logger = logging.getLogger(__name__)


@dataclass
class Waypoint:
    """Represents a waypoint in the game world."""
    id: str
    x: float
    y: float
    z: float
    description: str
    required_keys: List[str] = None
    is_exit: bool = False
    
    def __post_init__(self):
        if self.required_keys is None:
            self.required_keys = []


@dataclass
class GameState:
    """Container for current game state variables."""
    health: float = 100.0
    ammo: float = 50.0
    kill_count: int = 0
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    selected_weapon: int = 0
    items: Dict[str, int] = None
    mission_progress: float = 0.0
    
    def __post_init__(self):
        if self.items is None:
            self.items = {}


# Scenario configurations with default button sets and parameters
# Based on official ViZDoom scenarios: https://vizdoom.farama.org/environments/default/
SCENARIO_CONFIGS = {
    # Official ViZDoom scenario names
    "basic": {
        "config": "basic.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
        "ic_preset": "basic",
        "description": "Shoot the single monster - intro scenario",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("monster", 100.0, 0.0, 0.0, "Monster location"),
            Waypoint("exit", 200.0, 0.0, 0.0, "Exit point", is_exit=True)
        ]
    },
    "deadly_corridor": {
        "config": "deadly_corridor.cfg", 
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "deadly_corridor",
        "description": "Run the corridor to reach the vest, survive under fire",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("corridor_mid", 50.0, 0.0, 0.0, "Corridor midpoint"),
            Waypoint("vest", 100.0, 0.0, 0.0, "Vest location"),
            Waypoint("exit", 150.0, 0.0, 0.0, "Exit point", is_exit=True)
        ]
    },
    "deathmatch": {
        "config": "deathmatch.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "deathmatch",
        "description": "Open arena, survive and rack up kills",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("arena_center", 50.0, 0.0, 0.0, "Arena center"),
            Waypoint("powerup_1", 25.0, 25.0, 0.0, "Power-up location 1"),
            Waypoint("powerup_2", 75.0, 25.0, 0.0, "Power-up location 2")
        ]
    },
    "defend_center": {
        "config": "defend_the_center.cfg",
        "buttons": ["TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "defend_center",
        "description": "Stand center and fend off surrounding enemies",
        "waypoints": [
            Waypoint("center", 0.0, 0.0, 0.0, "Defense center position")
        ]
    },
    "defend_the_line": {
        "config": "defend_the_line.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "defend_the_line",
        "description": "Defend along a line vs. melee + shooters",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("line_center", 50.0, 0.0, 0.0, "Defense line center"),
            Waypoint("line_end", 100.0, 0.0, 0.0, "Defense line end")
        ]
    },
    "health_gathering": {
        "config": "health_gathering.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
        "ic_preset": "health_gathering",
        "description": "Survive on toxic floor by grabbing medkits",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("medkit_1", 25.0, 25.0, 0.0, "Medkit location 1"),
            Waypoint("medkit_2", 75.0, 25.0, 0.0, "Medkit location 2"),
            Waypoint("medkit_3", 50.0, 75.0, 0.0, "Medkit location 3")
        ]
    },
    "health_gathering_supreme": {
        "config": "health_gathering_supreme.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
        "ic_preset": "health_gathering",
        "description": "Advanced health gathering with more complex layout",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("medkit_1", 20.0, 20.0, 0.0, "Medkit location 1"),
            Waypoint("medkit_2", 80.0, 20.0, 0.0, "Medkit location 2"),
            Waypoint("medkit_3", 20.0, 80.0, 0.0, "Medkit location 3"),
            Waypoint("medkit_4", 80.0, 80.0, 0.0, "Medkit location 4"),
            Waypoint("medkit_5", 50.0, 50.0, 0.0, "Medkit location 5")
        ]
    },
    "my_way_home": {
        "config": "my_way_home.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
        "ic_preset": "my_way_home",
        "description": "Navigation/maze to reach the armor",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("key_1", 25.0, 25.0, 0.0, "Key location 1", required_keys=[]),
            Waypoint("door_1", 50.0, 25.0, 0.0, "Door 1", required_keys=["key_1"]),
            Waypoint("armor", 75.0, 75.0, 0.0, "Armor location"),
            Waypoint("exit", 100.0, 100.0, 0.0, "Exit point", is_exit=True)
        ]
    },
    "predict_position": {
        "config": "predict_position.cfg",
        "buttons": ["TURN_LEFT", "TURN_RIGHT", "ATTACK"],
        "ic_preset": "predict_position",
        "description": "Single rocket; time the shot on a moving target",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("target", 50.0, 0.0, 0.0, "Target location")
        ]
    },
    "take_cover": {
        "config": "take_cover.cfg",
        "buttons": ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD"],
        "ic_preset": "take_cover",
        "description": "Dodge incoming fireballs; only lateral moves",
        "waypoints": [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("cover_1", 25.0, 0.0, 0.0, "Cover position 1"),
            Waypoint("cover_2", 75.0, 0.0, 0.0, "Cover position 2")
        ]
    }
}

# Button mutual exclusions (cannot be pressed simultaneously)
BUTTON_EXCLUSIONS = [
    ["MOVE_LEFT", "MOVE_RIGHT"],
    ["MOVE_FORWARD", "MOVE_BACKWARD"], 
    ["TURN_LEFT", "TURN_RIGHT"]
]


class WaypointProvider:
    """Provides waypoint information and navigation assistance."""
    
    def __init__(self, scenario: str, waypoints: List[Waypoint] = None):
        self.scenario = scenario
        self.waypoints = waypoints or []
        self.current_waypoint_index = 0
        self.visited_waypoints = set()
        
        # Load waypoints from scenario config if not provided
        if not self.waypoints and scenario in SCENARIO_CONFIGS:
            self.waypoints = SCENARIO_CONFIGS[scenario].get("waypoints", [])
        
        logger.info(f"WaypointProvider initialized for scenario '{scenario}' with {len(self.waypoints)} waypoints")
    
    def get_current_waypoint(self) -> Optional[Waypoint]:
        """Get the current target waypoint."""
        if self.current_waypoint_index < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index]
        return None
    
    def get_next_waypoint(self) -> Optional[Waypoint]:
        """Get the next waypoint in sequence."""
        if self.current_waypoint_index + 1 < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index + 1]
        return None
    
    def advance_waypoint(self) -> Optional[Waypoint]:
        """Advance to the next waypoint and return it."""
        if self.current_waypoint_index < len(self.waypoints):
            current = self.waypoints[self.current_waypoint_index]
            self.visited_waypoints.add(current.id)
            self.current_waypoint_index += 1
            logger.info(f"Advanced to waypoint {self.current_waypoint_index}: {current.description}")
            return self.get_current_waypoint()
        return None
    
    def is_waypoint_reached(self, position: Tuple[float, float, float], threshold: float = 10.0) -> bool:
        """Check if current waypoint has been reached."""
        current = self.get_current_waypoint()
        if current is None:
            return False
        
        distance = np.sqrt(
            (position[0] - current.x) ** 2 + 
            (position[1] - current.y) ** 2 + 
            (position[2] - current.z) ** 2
        )
        return distance <= threshold
    
    def can_reach_waypoint(self, waypoint: Waypoint, items: Dict[str, int]) -> bool:
        """Check if waypoint can be reached with current items."""
        for required_key in waypoint.required_keys:
            if items.get(required_key, 0) == 0:
                return False
        return True
    
    def get_progress(self) -> float:
        """Get progress through waypoints (0.0 to 1.0)."""
        if not self.waypoints:
            return 1.0
        return self.current_waypoint_index / len(self.waypoints)
    
    def reset(self) -> None:
        """Reset waypoint progress."""
        self.current_waypoint_index = 0
        self.visited_waypoints.clear()
        logger.info("WaypointProvider reset")


class ActionSpaceAdapter:
    """Adapter for multi-binary action spaces with mutual exclusions."""
    
    def __init__(self, buttons: List[str], multi_binary: bool = True):
        self.buttons = buttons
        self.n_buttons = len(buttons)
        self.multi_binary = multi_binary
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
        if not self.multi_binary:
            # Discrete mode: return single action index
            return np.random.randint(0, self.n_buttons + 1)  # +1 for no-op
        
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
        if not self.multi_binary:
            return action  # No exclusions for discrete mode
        
        action = action.copy()
        
        for exclusion_group in self.exclusion_groups:
            # If multiple buttons in exclusion group are pressed, keep only the first one
            pressed_indices = [i for i in exclusion_group if action[i] == 1]
            if len(pressed_indices) > 1:
                for i in pressed_indices[1:]:
                    action[i] = 0
        
        return action
    
    def sample(self) -> np.ndarray:
        """Sample an action (alias for sample_valid_action)."""
        return self.sample_valid_action()
    
    def process_action(self, action: np.ndarray) -> np.ndarray:
        """Process and validate an action (alias for enforce_exclusions)."""
        return self.enforce_exclusions(action)


class VizDoomEnv(gym.Env):
    """ViZDoom environment implementing Gymnasium API with multi-binary actions."""

    def __init__(
        self,
        scenario: str = "basic",
        wad_path: Optional[str] = None,
        resolution: Union[int, Tuple[int, int]] = 128,
        frame_skip: int = 4,
        grayscale: bool = True,
        buttons: Optional[List[str]] = None,
        multi_binary: bool = True,
        seed: Optional[int] = None,
        render: bool = False,
        event_callback: Optional[Callable[[DomainEvent], None]] = None,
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
            event_callback: Callback function for domain events
        """
        if not VIZDOOM_AVAILABLE:
            raise ImportError(
                "vizdoom is not installed. Please install it with: pip install vizdoom"
            )

        super().__init__()
        
        self.scenario = scenario
        # Handle resolution as tuple or int
        if isinstance(resolution, tuple):
            self.resolution = resolution  # Keep as tuple for compatibility
        else:
            self.resolution = (resolution, resolution)  # Convert to tuple
        self.frame_skip = frame_skip
        self.grayscale = grayscale
        self.multi_binary = multi_binary
        self._seed = seed
        self.render = render
        self.event_callback = event_callback
        
        # Get scenario configuration
        if scenario in SCENARIO_CONFIGS:
            config = SCENARIO_CONFIGS[scenario]
            self.config_path = wad_path or config["config"]
            self.buttons = buttons or config["buttons"]
            self.ic_preset = config["ic_preset"]
            self.waypoints = config.get("waypoints", [])
        else:
            self.config_path = wad_path or f"{scenario}.cfg"
            self.buttons = buttons or ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
            self.ic_preset = "basic"
            self.waypoints = []
        
        # Initialize waypoint provider
        self.waypoint_provider = WaypointProvider(scenario, self.waypoints)
        
        # Initialize action space adapter
        self.action_adapter = ActionSpaceAdapter(self.buttons, multi_binary=self.multi_binary)
        
        # Map buttons to ViZDoom button constants (needed for _setup_game)
        self.button_map = self._create_button_map()
        
        # Initialize ViZDoom game
        self.game = vzd.DoomGame()
        self._setup_game()
        
        # Define action and observation spaces
        if self.multi_binary:
            # Multi-binary action space: one bit per button
            self.action_space = spaces.MultiBinary(len(self.buttons))
        else:
            # Discrete action space: one action per button + no-op
            self.action_space = spaces.Discrete(len(self.buttons) + 1)
        
        if grayscale:
            obs_shape = (self.resolution[0], self.resolution[1])
        else:
            obs_shape = (self.resolution[0], self.resolution[1], 3)
            
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )
        
        # State tracking for info and events
        self.previous_state = GameState()
        self.current_state = GameState()
        self.previous_frame = None
        self.episode_step = 0
        
        # Event thresholds
        self.health_low_threshold = 30.0
        self.ammo_low_threshold = 10.0
        self.enemy_probability_threshold = 0.5
        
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
        if os.path.isabs(self.config_path):
            config_path = self.config_path
        else:
            # Try to find in ViZDoom scenarios
            scenarios_path = vzd.scenarios_path
            
            # Handle different file extensions
            possible_paths = [
                os.path.join(scenarios_path, self.config_path),
                os.path.join(scenarios_path, f"{self.config_path}"),
                self.config_path,
                f"{self.config_path}"
            ]
            
            config_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    config_path = path
                    break
            
            if config_path is None:
                # Fall back to basic scenario
                config_path = os.path.join(scenarios_path, "basic.cfg")
                if not os.path.exists(config_path):
                    raise FileNotFoundError(f"Could not find ViZDoom scenario file: {self.config_path}")

        self.game.load_config(config_path)
        
        # Set screen resolution and format
        doom_resolution = self._get_vizdoom_resolution(self.resolution[0])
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
        self.game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)
        self.game.add_available_game_variable(vzd.GameVariable.POSITION_X)
        self.game.add_available_game_variable(vzd.GameVariable.POSITION_Y)
        self.game.add_available_game_variable(vzd.GameVariable.POSITION_Z)
        self.game.add_available_game_variable(vzd.GameVariable.SELECTED_WEAPON)
        
        # Set other game settings
        self.game.set_window_visible(self.render)
        self.game.set_sound_enabled(False)
        
        if self._seed is not None:
            self.game.set_seed(self._seed)
        
        # Initialize game
        self.game.init()

    def _get_game_state(self) -> GameState:
        """Get current game state variables."""
        if self.game.is_episode_finished():
            return GameState()
        
        state = GameState(
            health=self.game.get_game_variable(vzd.GameVariable.HEALTH),
            ammo=self.game.get_game_variable(vzd.GameVariable.AMMO2),
            kill_count=self.game.get_game_variable(vzd.GameVariable.KILLCOUNT),
            position=(
                self.game.get_game_variable(vzd.GameVariable.POSITION_X),
                self.game.get_game_variable(vzd.GameVariable.POSITION_Y),
                self.game.get_game_variable(vzd.GameVariable.POSITION_Z)
            ),
            selected_weapon=self.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON),
            items={},  # TODO: Implement item tracking if available
            mission_progress=0.0  # TODO: Implement mission progress if available
        )
        
        return state

    def _emit_event(self, event: DomainEvent) -> None:
        """Emit a domain event via callback."""
        if self.event_callback is not None:
            try:
                self.event_callback(event)
                logger.debug(f"Emitted event: {event.event_type}")
            except Exception as e:
                logger.error(f"Error in event callback: {e}")

    def _check_and_emit_events(self) -> None:
        """Check for events and emit them."""
        # Check for enemy killed
        if self.current_state.kill_count > self.previous_state.kill_count:
            kills = self.current_state.kill_count - self.previous_state.kill_count
            self._emit_event(EnemyKilled(kills))
        
        # Check for damage taken
        damage_taken = max(0, self.previous_state.health - self.current_state.health)
        if damage_taken > 0:
            self._emit_event(TookDamage(damage_taken, self.current_state.health))
        
        # Check for low health
        if self.current_state.health <= self.health_low_threshold and self.previous_state.health > self.health_low_threshold:
            self._emit_event(HealthLow(self.current_state.health))
        
        # Check for low ammo
        if self.current_state.ammo <= self.ammo_low_threshold and self.previous_state.ammo > self.ammo_low_threshold:
            self._emit_event(AmmoLow(self.current_state.ammo))
        
        # Check for waypoint reached
        if self.waypoint_provider.is_waypoint_reached(self.current_state.position):
            current_waypoint = self.waypoint_provider.get_current_waypoint()
            if current_waypoint:
                self._emit_event(WaypointReached(current_waypoint.id, (current_waypoint.x, current_waypoint.y)))
                self.waypoint_provider.advance_waypoint()
        
        # Check for scenario completion
        if self.game.is_episode_finished():
            self._emit_event(ScenarioCompleted(0.0))  # TODO: Get actual score

    def _preprocess_observation(self, screen_buffer: np.ndarray) -> np.ndarray:
        """Preprocess screen buffer to target resolution."""
        if screen_buffer is None:
            # Return black screen if no buffer
            if self.grayscale:
                return np.zeros((self.resolution[0], self.resolution[1]), dtype=np.uint8)
            else:
                return np.zeros((self.resolution[0], self.resolution[1], 3), dtype=np.uint8)
        
        # ViZDoom returns (H, W) for grayscale, (H, W, C) for RGB
        if self.grayscale:
            obs = screen_buffer
        else:
            obs = screen_buffer
        
        # Resize to target resolution if needed
        if obs.shape[0] != self.resolution[0] or obs.shape[1] != self.resolution[1]:
            import cv2
            if self.grayscale:
                obs = cv2.resize(obs, (self.resolution[0], self.resolution[1]))
            else:
                obs = cv2.resize(obs, (self.resolution[0], self.resolution[1]))
        
        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Get environment info including health, ammo, damage tracking."""
        # Calculate changes
        health_delta = self.current_state.health - self.previous_state.health
        ammo_delta = self.previous_state.ammo - self.current_state.ammo  # Positive when ammo used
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
            "health": self.current_state.health,
            "prev_health": self.previous_state.health,
            "ammo": self.current_state.ammo,
            "prev_ammo": self.previous_state.ammo,
            "kill_count": self.current_state.kill_count,
            "position": self.current_state.position,
            "selected_weapon": self.current_state.selected_weapon,
            "items": self.current_state.items,
            "mission_progress": self.current_state.mission_progress,
            "damage_taken": damage_taken,
            "ammo_used": ammo_used,
            "frame_delta": frame_delta,
            "episode_step": self.episode_step,
            "ic_preset": self.ic_preset,
            "current_waypoint": self.waypoint_provider.get_current_waypoint(),
            "waypoint_progress": self.waypoint_provider.get_progress(),
        }
        
        # Update previous values
        self.previous_state = self.current_state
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
        self.current_state = self._get_game_state()
        self.previous_state = self.current_state
        self.previous_frame = self.game.get_state().screen_buffer.copy()
        
        # Reset waypoint provider
        self.waypoint_provider.reset()
        
        # Get initial observation
        obs = self._preprocess_observation(self.game.get_state().screen_buffer)
        info = self._get_info()
        
        return obs, info

    def step(self, action: Union[np.ndarray, int]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute action and return next state."""
        self.episode_step += 1
        
        # Convert action to multi-binary if needed (for backward compatibility)
        if isinstance(action, int):
            # Validate discrete action
            if action < 0 or action >= len(self.buttons):
                raise ValueError(f"Invalid action {action}. Must be in range [0, {len(self.buttons)-1}]")
            # Convert discrete action to multi-binary
            multi_action = np.zeros(len(self.buttons), dtype=np.int32)
            multi_action[action] = 1
        else:
            # Validate multi-binary action
            if not isinstance(action, (np.ndarray, list)):
                raise TypeError(f"Action must be int, list, or numpy array, got {type(action)}")
            multi_action = np.array(action, dtype=np.int32)
            if multi_action.shape != (len(self.buttons),):
                raise ValueError(f"Action shape {multi_action.shape} must be ({len(self.buttons)},)")
            if not np.all((multi_action == 0) | (multi_action == 1)):
                raise ValueError("Multi-binary action must contain only 0s and 1s")
        
        # Enforce mutual exclusions
        multi_action = self.action_adapter.enforce_exclusions(multi_action)
        
        # Convert to ViZDoom action format (list of button presses)
        doom_action = multi_action.tolist()
        
        # Execute action with frame skipping
        reward = self.game.make_action(doom_action, self.frame_skip)
        
        # Update game state
        self.current_state = self._get_game_state()
        
        # Check for events and emit them
        self._check_and_emit_events()
        
        # Check if episode is finished
        done = self.game.is_episode_finished()
        truncated = False  # ViZDoom handles its own episode termination
        
        # Get observation and info
        if not done:
            obs = self._preprocess_observation(self.game.get_state().screen_buffer)
        else:
            # Return black screen if episode finished
            if self.grayscale:
                obs = np.zeros((self.resolution[0], self.resolution[1]), dtype=np.uint8)
            else:
                obs = np.zeros((self.resolution[0], self.resolution[1], 3), dtype=np.uint8)
        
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
            return np.zeros((self.resolution[0], self.resolution[1], 3), dtype=np.uint8)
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
    
    def get_game_state(self) -> GameState:
        """Get current game state."""
        return self.current_state
    
    def get_waypoint_provider(self) -> WaypointProvider:
        """Get the waypoint provider."""
        return self.waypoint_provider
    
    def set_event_callback(self, callback: Callable[[DomainEvent], None]) -> None:
        """Set the event callback function."""
        self.event_callback = callback
    
    def get_kill_count(self) -> int:
        """Get current kill count."""
        return self.current_state.kill_count
    
    def get_health(self) -> float:
        """Get current health."""
        return self.current_state.health
    
    def get_ammo(self) -> float:
        """Get current ammo."""
        return self.current_state.ammo
    
    def get_position(self) -> Tuple[float, float, float]:
        """Get current position."""
        return self.current_state.position
    
    def get_selected_weapon(self) -> int:
        """Get currently selected weapon."""
        return self.current_state.selected_weapon
    
    def get_items(self) -> Dict[str, int]:
        """Get current items."""
        return self.current_state.items.copy()


def create_vizdoom_env(
    scenario: str = "basic",
    resolution: int = 128,
    frame_skip: int = 4,
    event_callback: Optional[Callable[[DomainEvent], None]] = None,
    **kwargs
) -> VizDoomEnv:
    """Factory function to create ViZDoom environment."""
    return VizDoomEnv(
        scenario=scenario,
        resolution=resolution,
        frame_skip=frame_skip,
        event_callback=event_callback,
        **kwargs
    )

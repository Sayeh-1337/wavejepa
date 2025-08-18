"""Quick demo of engagement behavior for ViZDoom Deadly Corridor with enemy detection visualization."""

import logging
import numpy as np
import vizdoom as vzd
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuickEngagementAgent:
    """Very simple agent that demonstrates engagement behavior with enemy detection visualization."""
    
    def __init__(self):
        self.step_count = 0
        self.current_state = "EXPLORE"
        self.strafe_counter = 0
        self.attack_counter = 0
        self.strafe_direction = 1  # 1 for right, -1 for left
        self.enemy_detected_frames = 0
        self.enemy_locations = []  # Store detected enemy locations
        self.show_debug = True  # Show visual debugging
        
    def detect_enemies(self, screen):
        """Enhanced enemy detection with location tracking."""
        if screen is None:
            return 0.0, []
        
        # Convert to grayscale if needed
        if len(screen.shape) == 3:
            gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        else:
            gray = screen
        
        # Apply edge detection to find potential enemies
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours (potential enemies)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        enemy_prob = 0.0
        enemy_locations = []
        
        for contour in contours:
            # Filter by size (enemies are typically medium-sized objects)
            area = cv2.contourArea(contour)
            if 100 < area < 2000:  # Adjust these thresholds as needed
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate center
                center_x = x + w // 2
                center_y = y + h // 2
                
                # Check if it's in the center area (likely an enemy)
                screen_center_x = gray.shape[1] // 2
                screen_center_y = gray.shape[0] // 2
                
                # Distance from center
                distance_from_center = np.sqrt((center_x - screen_center_x)**2 + (center_y - screen_center_y)**2)
                
                # Enemies are typically in the center area
                if distance_from_center < 60:  # Adjust threshold
                    enemy_locations.append((center_x, center_y, w, h))
                    enemy_prob += 0.3  # Increase probability for each detected enemy
        
        # Also check overall screen variance as backup
        variance = np.var(gray)
        variance_prob = min(1.0, variance * 0.01)
        enemy_prob = max(enemy_prob, variance_prob)
        
        return min(1.0, enemy_prob), enemy_locations
    
    def draw_debug_overlay(self, screen, enemy_locations):
        """Draw debug overlay showing enemy detection."""
        if not self.show_debug or screen is None:
            return screen
        
        # Convert to RGB if grayscale
        if len(screen.shape) == 2:
            debug_screen = cv2.cvtColor(screen, cv2.COLOR_GRAY2RGB)
        else:
            debug_screen = screen.copy()
        
        # Draw enemy detection boxes
        for x, y, w, h in enemy_locations:
            # Draw red rectangle around detected enemy
            cv2.rectangle(debug_screen, (x-w//2, y-h//2), (x+w//2, y+h//2), (0, 0, 255), 2)
            cv2.putText(debug_screen, "ENEMY", (x-w//2, y-h//2-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
        
        # Draw crosshair in center
        center_x = debug_screen.shape[1] // 2
        center_y = debug_screen.shape[0] // 2
        cv2.line(debug_screen, (center_x-10, center_y), (center_x+10, center_y), (0, 255, 0), 1)
        cv2.line(debug_screen, (center_x, center_y-10), (center_x, center_y+10), (0, 255, 0), 1)
        
        # Draw state information
        cv2.putText(debug_screen, f"State: {self.current_state}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(debug_screen, f"Enemies: {len(enemy_locations)}", (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return debug_screen
        
    def act(self, game_state):
        """Simple action selection based on game state with enhanced enemy detection."""
        self.step_count += 1
        
        # Get game variables
        health = game_state.game_variables[0] if len(game_state.game_variables) > 0 else 100
        ammo = game_state.game_variables[1] if len(game_state.game_variables) > 1 else 50
        kill_count = game_state.game_variables[2] if len(game_state.game_variables) > 2 else 0
        
        # Enhanced enemy detection
        screen = game_state.screen_buffer
        enemy_prob, enemy_locations = self.detect_enemies(screen)
        self.enemy_locations = enemy_locations
        
        # Draw debug overlay
        if self.show_debug and screen is not None:
            debug_screen = self.draw_debug_overlay(screen, enemy_locations)
            # Show debug window
            cv2.imshow("Enemy Detection Debug", debug_screen)
            cv2.waitKey(1)
        
        # State machine logic with better enemy detection
        if enemy_prob > 0.2 or len(enemy_locations) > 0:
            self.enemy_detected_frames += 1
            if self.enemy_detected_frames > 2:  # Faster confirmation
                if self.current_state != "ENGAGE":
                    self.current_state = "ENGAGE"
                    self.strafe_counter = 0
                    self.attack_counter = 0
                    logger.info(f"ENEMY DETECTED - {len(enemy_locations)} enemies at locations: {enemy_locations}")
        else:
            self.enemy_detected_frames = 0
            if self.current_state == "ENGAGE":
                self.current_state = "EXPLORE"
                logger.info("No enemies - Switching to EXPLORE mode")
        
        # Action selection with enemy location awareness
        if self.current_state == "ENGAGE":
            # Strafe and attack behavior with enemy tracking
            self.strafe_counter += 1
            self.attack_counter += 1
            
            # If we have enemy locations, try to aim at them
            if len(enemy_locations) > 0:
                # Get closest enemy
                closest_enemy = min(enemy_locations, key=lambda loc: abs(loc[0] - screen.shape[1]//2))
                enemy_x = closest_enemy[0]
                screen_center_x = screen.shape[1] // 2
                
                # Aim at enemy
                if abs(enemy_x - screen_center_x) > 10:  # If enemy is not centered
                    if enemy_x < screen_center_x:
                        action = [0, 0, 0, 0, 1, 0, 0]  # TURN_LEFT
                    else:
                        action = [0, 0, 0, 0, 0, 1, 0]  # TURN_RIGHT
                else:
                    # Enemy is centered, attack
                    action = [0, 0, 0, 0, 0, 0, 1]  # ATTACK
            else:
                # Standard strafe and attack behavior
                if self.strafe_counter >= 4:
                    self.strafe_counter = 0
                    if self.strafe_direction == 1:
                        action = [0, 1, 0, 0, 0, 0, 0]  # MOVE_RIGHT
                        self.strafe_direction = -1
                    else:
                        action = [1, 0, 0, 0, 0, 0, 0]  # MOVE_LEFT
                        self.strafe_direction = 1
                elif self.attack_counter >= 2:
                    self.attack_counter = 0
                    action = [0, 0, 0, 0, 0, 0, 1]  # ATTACK
                else:
                    action = [0, 0, 1, 0, 0, 0, 0]  # MOVE_FORWARD
        else:
            # Explore behavior
            if self.step_count % 30 == 0:  # Turn occasionally
                action = [0, 0, 0, 0, 0, 1, 0]  # TURN_RIGHT
            else:
                action = [0, 0, 1, 0, 0, 0, 0]  # MOVE_FORWARD
        
        return action
    
    def reset(self):
        """Reset agent state."""
        self.step_count = 0
        self.current_state = "EXPLORE"
        self.strafe_counter = 0
        self.attack_counter = 0
        self.strafe_direction = 1
        self.enemy_detected_frames = 0
        self.enemy_locations = []
        cv2.destroyAllWindows()  # Close debug windows


def main():
    """Run quick engagement demo with enemy detection visualization."""
    logger.info("Starting Quick Engagement Demo with Enemy Detection Visualization")
    
    # Create game
    game = vzd.DoomGame()
    
    # Find the correct config path
    import os
    scenarios_path = vzd.scenarios_path
    config_path = os.path.join(scenarios_path, "deadly_corridor.cfg")
    logger.info(f"Loading config from: {config_path}")
    
    game.load_config(config_path)
    game.set_window_visible(True)  # Show the window
    game.set_mode(vzd.Mode.PLAYER)
    game.set_screen_format(vzd.ScreenFormat.RGB24)  # Use RGB for better visualization
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    
    # Set up buttons
    game.set_available_buttons([
        vzd.Button.MOVE_LEFT,
        vzd.Button.MOVE_RIGHT,
        vzd.Button.MOVE_FORWARD,
        vzd.Button.MOVE_BACKWARD,
        vzd.Button.TURN_LEFT,
        vzd.Button.TURN_RIGHT,
        vzd.Button.ATTACK
    ])
    
    game.init()
    
    # Create agent
    agent = QuickEngagementAgent()
    
    # Run episodes
    episodes = 3
    total_rewards = []
    
    for episode in range(episodes):
        logger.info(f"Episode {episode + 1}/{episodes}")
        
        game.new_episode()
        agent.reset()
        
        episode_reward = 0
        step_count = 0
        max_steps = 500
        
        while not game.is_episode_finished() and step_count < max_steps:
            state = game.get_state()
            
            if state is None:
                break
            
            # Get action from agent
            action = agent.act(state)
            
            # Take action
            reward = game.make_action(action)
            episode_reward += reward
            step_count += 1
            
            # Log progress
            if step_count % 50 == 0:
                logger.info(f"Step {step_count}: Reward={reward:.2f}, Total={episode_reward:.2f}, State={agent.current_state}, Enemies={len(agent.enemy_locations)}")
            
            # Check if won
            if game.is_episode_finished():
                if game.get_total_reward() > 0:
                    logger.info(f"Episode {episode + 1} WON! Total reward: {episode_reward:.2f}")
                else:
                    logger.info(f"Episode {episode + 1} finished. Total reward: {episode_reward:.2f}")
        
        total_rewards.append(episode_reward)
        logger.info(f"Episode {episode + 1} completed: {step_count} steps, reward: {episode_reward:.2f}")
    
    # Final statistics
    avg_reward = np.mean(total_rewards)
    logger.info(f"Demo completed!")
    logger.info(f"Average reward: {avg_reward:.2f}")
    logger.info(f"Total episodes: {episodes}")
    
    cv2.destroyAllWindows()
    game.close()


if __name__ == "__main__":
    main()

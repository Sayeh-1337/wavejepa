# Deadly Corridor Enhancements

This document describes the comprehensive enhancements made to improve the agent's performance in the deadly corridor scenario, focusing on **targeted shooting**, **navigation**, **lateral movement**, and **armor collection**.

## 🎯 Overview

The deadly corridor scenario requires the agent to:
1. **Eliminate enemies** with targeted shooting
2. **Navigate efficiently** through the corridor
3. **Use lateral movement** to avoid enemy fire
4. **Collect the armor** at the end of the corridor

## 🚀 Key Enhancements

### 1. Targeted Shooting Improvements

#### Enhanced Perception
- **Higher resolution**: Increased from 128x128 to 160x160 for better enemy detection
- **Deeper network**: Added 512-dimension layer for better feature extraction
- **Enhanced monitoring**: Enemy heatmap with 64x64 resolution

#### Improved Aim Mechanics
- **Aim bonus**: Added `w_aim: -0.05` to intrinsic cost for targeted shooting
- **Precision skills**: New `precision_shooting` skill with better timing
- **Burst patterns**: Short 3-frame bursts for accuracy
- **Aim threshold**: 0.7 threshold for shooting decisions

#### Enhanced Skills
```python
# Precision shooting skill
precision_shooting_actions = []
for i in range(10):
    action = np.zeros(7)
    if i < 2:
        action[4] = 1  # TURN_LEFT for targeting
    elif i < 4:
        action[5] = 1  # TURN_RIGHT for targeting
    elif i < 6:
        action[6] = 1  # ATTACK (precise shots)
    precision_shooting_actions.append(action)
```

### 2. Lateral Movement Enhancements

#### Movement Rewards
- **Lateral bonus**: Added `w_lateral: -0.02` to encourage strafing
- **Reduced stall penalty**: Lowered from 0.05 to 0.01 to encourage movement
- **Alternating patterns**: Enhanced strafe-burst with left-right alternation

#### Evasion Skills
```python
# Lateral dodge skill
lateral_dodge_actions = []
for i in range(8):
    action = np.zeros(7)
    if i < 4:
        action[0] = 1  # MOVE_LEFT
    else:
        action[1] = 1  # MOVE_RIGHT
    lateral_dodge_actions.append(action)
```

#### Enhanced Strafe Patterns
- **Better timing**: Attack every 2nd frame instead of 3rd
- **Longer sequences**: 16-frame patterns for sustained movement
- **Cover fire**: Shooting while moving laterally

### 3. Navigation Improvements

#### Progress Tracking
- **Forward progress bonus**: `w_progress: -0.1` for moving toward armor
- **Position tracking**: Monitor X-position changes
- **Navigation skills**: Efficient movement with lateral adjustments

#### Enhanced Planning
- **Longer horizon**: Increased from 20 to 25 steps
- **More candidates**: Increased from 256 to 512 planning candidates
- **Better CEM**: 4 iterations with 0.15 elite fraction

#### Navigation Skills
```python
# Efficient navigation skill
navigation_actions = []
for i in range(20):
    action = np.zeros(7)
    action[2] = 1  # MOVE_FORWARD (primary movement)
    if i % 4 == 0:
        action[0] = 1  # MOVE_LEFT (lateral adjustment)
    elif i % 4 == 2:
        action[1] = 1  # MOVE_RIGHT (lateral adjustment)
    navigation_actions.append(action)
```

### 4. Armor Collection Focus

#### Goal-Oriented Behavior
- **Major armor bonus**: `w_armor: -0.5` for collecting armor
- **Armor rush skill**: Fast movement toward the goal
- **Progress rewards**: Continuous rewards for forward movement

#### Armor Rush Skill
```python
# Armor rush skill
armor_rush_actions = []
for i in range(25):
    action = np.zeros(7)
    action[2] = 1  # MOVE_FORWARD (fast movement)
    if i % 5 == 0:  # Occasional lateral movement for evasion
        action[0] = 1  # MOVE_LEFT
    elif i % 5 == 2:
        action[1] = 1  # MOVE_RIGHT
    elif i % 3 == 0:  # Minimal shooting to clear path
        action[6] = 1  # ATTACK
    armor_rush_actions.append(action)
```

### 5. LLM Guidance Enhancements

#### Scenario-Specific Prompts
```python
SYSTEM_DEADLY_CORRIDOR = """You are a tactical AI helping an agent navigate a deadly corridor in DOOM.
Your primary objectives are:
1. ELIMINATE ENEMIES: Use targeted shooting to eliminate threats efficiently
2. LATERAL MOVEMENT: Use strafing and lateral movement to avoid enemy fire
3. NAVIGATION: Progress efficiently through the corridor toward the armor
4. SURVIVAL: Maintain health and situational awareness
5. ARMOR COLLECTION: Reach and collect the armor at the end of the corridor
"""
```

#### Enhanced Planning
- **More frequent replanning**: Every 25 steps instead of 30
- **Lower temperature**: 0.05 for more focused guidance
- **Skill descriptions**: Detailed skill information in prompts

### 6. Technical Improvements

#### Enhanced Architecture
- **Larger grid**: 10x10 instead of 8x8 for better spatial awareness
- **More CA steps**: 4 steps instead of 3 for better prediction
- **Higher EMA**: 0.998 for stability
- **Larger hidden dimensions**: 256 instead of 128

#### Better Training
- **Lower learning rate**: 1e-4 for stability
- **Larger batch size**: 32 for better gradients
- **More warmup**: 50 episodes instead of 20
- **Longer episodes**: 3000 steps for completion

## 📊 Configuration Comparison

| Setting | Original | Enhanced | Improvement |
|---------|----------|----------|-------------|
| Resolution | 128x128 | 160x160 | +25% detail |
| Grid size | 8x8 | 10x10 | +56% spatial info |
| Planning horizon | 20 | 25 | +25% lookahead |
| Planning candidates | 256 | 512 | +100% options |
| CA steps | 3 | 4 | +33% prediction |
| Skills | 3 basic | 10 enhanced | +233% variety |
| LLM replanning | 30 steps | 25 steps | +20% frequency |

## 🎮 Enhanced Skills List

1. **enhanced_strafe_burst**: Lateral movement with targeted shooting
2. **targeted_peek_right**: Precise targeting and shooting
3. **enhanced_cover_fire**: Shooting while moving laterally
4. **forward_advance**: Forward movement with intermittent shooting
5. **lateral_dodge**: Quick evasion maneuvers
6. **precision_shooting**: Accurate targeting and firing
7. **efficient_navigation**: Forward movement with lateral adjustments
8. **combat_retreat**: Backward movement with covering fire
9. **armor_rush**: Fast movement toward armor
10. **tactical_positioning**: Complex movement for optimal positioning

## 🧪 Testing

Run the test script to validate the enhancements:

```bash
python test_deadly_corridor_enhanced.py
```

This will:
- Validate the configuration
- Test enhanced skills
- Verify intrinsic cost improvements
- Show enhancement summary

## 🚀 Usage

Train with the enhanced configuration:

```bash
python -m wavejepa.cli.train_vizdoom --config examples/config_deadly_corridor_enhanced.yaml
```

## 📈 Expected Improvements

### Combat Performance
- **Better accuracy**: Higher resolution and aim bonuses
- **Efficient shooting**: Short bursts with good timing
- **Target prioritization**: Focus on closest threats

### Movement Quality
- **Active evasion**: Consistent lateral movement
- **Smooth navigation**: Forward progress with adjustments
- **Tactical positioning**: Optimal angles for combat

### Goal Achievement
- **Armor focus**: Strong rewards for reaching the goal
- **Progress tracking**: Continuous forward movement
- **Efficient completion**: Faster corridor traversal

### Survival Rate
- **Damage avoidance**: Better lateral movement
- **Health management**: Focus on survival
- **Situational awareness**: Enhanced monitoring

## 🔧 Customization

The enhanced configuration can be further customized:

### Adjusting Combat Aggressiveness
```yaml
intrinsic_cost:
  w_aim: -0.1  # More aggressive shooting
  w_ammo: 0.02  # Less ammo penalty
```

### Modifying Movement Patterns
```yaml
intrinsic_cost:
  w_lateral: -0.05  # More lateral movement
  w_stall: 0.005  # Less stall penalty
```

### Changing Goal Focus
```yaml
intrinsic_cost:
  w_armor: -1.0  # Stronger armor focus
  w_progress: -0.2  # More progress reward
```

## 🎯 Performance Metrics

Monitor these metrics to assess improvement:

1. **Enemy elimination rate**: Percentage of enemies killed
2. **Damage taken**: Total damage received
3. **Armor collection rate**: Success rate in reaching armor
4. **Episode completion time**: Time to finish corridor
5. **Lateral movement frequency**: Strafe usage
6. **Shooting accuracy**: Hit rate on enemies

## 🔄 Future Enhancements

Potential further improvements:

1. **Dynamic skill selection**: Choose skills based on situation
2. **Enemy type recognition**: Different strategies for different enemies
3. **Cover utilization**: Better use of environmental cover
4. **Ammo management**: More sophisticated ammo conservation
5. **Health-based tactics**: Adjust strategy based on health level

## 📝 Notes

- The enhanced configuration requires more computational resources
- Training may take longer due to increased complexity
- Monitor memory usage with the enhanced settings
- Consider reducing batch size if memory is limited

---

*This enhanced configuration represents a comprehensive improvement to the deadly corridor agent, focusing on the specific requirements of targeted shooting, navigation, lateral movement, and armor collection.*

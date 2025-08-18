# Superintelligence Behavior & Performance

This document describes the enhanced superintelligence components that have been added to the WaveJEPA DOOM agent, following Clean Architecture principles and SOLID OOP design patterns.

## Overview

The superintelligence system consists of several key components that work together to provide advanced behavioral capabilities:

1. **Event Bus** - Observer pattern for domain events
2. **Goal Manager** - Hierarchical goal management
3. **Agent State Machine** - Finite state machine for behavior
4. **Candidate Mixer** - Mixed planning strategies
5. **Macro Actions** - Command pattern for complex behaviors
6. **Enhanced Intrinsic Cost** - Bounded cost terms

## Architecture

### Clean Architecture Boundaries

- **Domain Layer**: Pure Python interfaces and types (no framework dependencies)
- **Application Layer**: Orchestration components (EventBus, GoalManager, StateMachine)
- **Infrastructure Layer**: Concrete implementations (CandidateMixer, MacroActions)

### Design Patterns Used

- **Observer Pattern**: EventBus for domain events
- **State Pattern**: AgentStateMachine for behavior states
- **Command Pattern**: MacroActions for complex behaviors
- **Strategy Pattern**: CandidateMixer for planning strategies
- **Factory Pattern**: Component creation from configuration

## Components

### 1. Event Bus (Observer Pattern)

The `InMemoryEventBus` provides a synchronous event system for domain events:

```python
from wavejepa.application.events import InMemoryEventBus
from wavejepa.domain.interfaces import EnemySpotted, EnemyKilled

# Create event bus
event_bus = InMemoryEventBus()

# Subscribe to events
def handle_enemy_spotted(event):
    print(f"Enemy spotted with probability {event.enemy_prob}")

event_bus.subscribe("enemy_spotted", handle_enemy_spotted)

# Publish events
event_bus.publish(EnemySpotted(0.8, (10.0, 20.0)))
```

**Domain Events:**
- `EnemySpotted(enemy_prob, position)`
- `EnemyKilled(kill_count)`
- `TookDamage(damage, health)`
- `AmmoLow(ammo, threshold)`
- `HealthLow(health, threshold)`
- `WaypointReached(waypoint_id, position)`
- `KeyItemPicked(item_name)`
- `ScenarioCompleted(score)`

### 2. Goal Manager (Hierarchical Goals)

The `HierarchicalGoalManager` manages complex scenarios with subgoals:

```python
from wavejepa.application.goal_manager import HierarchicalGoalManager, GoalFactory

# Create goal manager
goal_manager = HierarchicalGoalManager()

# Create scenario with subgoals
scenario = GoalFactory.create_deadly_corridor_scenario()
goal_manager.set_scenario_goal(scenario)

# Update state and advance goals
goal_manager.update_state({
    "kill_count": 3,
    "position": (50.0, 25.0),
    "health": 100,
    "ammo": 30
})
```

**Goal Types:**
- `ClearRoomGoal(room_id, required_kills)` - Clear enemies from room
- `ReachWaypointGoal(waypoint_id, position, tolerance)` - Navigate to waypoint
- `AcquireKeyGoal(key_name)` - Collect key item
- `ExitLevelGoal()` - Complete level

### 3. Agent State Machine (State Pattern)

The `FiniteStateMachine` manages agent behavior states:

```python
from wavejepa.application.agent_state_machine import FiniteStateMachine
from wavejepa.domain.interfaces import AgentState

# Create state machine
fsm = FiniteStateMachine(action_space_size=8)

# Get current state
current_state = fsm.get_current_state()  # AgentState.EXPLORE

# Transition based on events
fsm.transition(EnemySpotted(0.8, (10.0, 20.0)))
```

**States:**
- `EXPLORE` - Search for enemies and objectives
- `ENGAGE` - Fight enemies
- `EVADE` - Avoid threats and find cover
- `RELOAD` - Find ammo or wait for reload
- `NAVIGATE_TO_GOAL` - Move towards objective
- `COMPLETE` - Scenario finished

### 4. Candidate Mixer (Strategy Pattern)

The `MixedCandidateMixer` provides diverse planning candidates:

```python
from wavejepa.infrastructure.planner.candidate_mixer import MixedCandidateMixer

# Create candidate mixer
mixer = MixedCandidateMixer(
    action_space_size=8,
    random_ratio=0.6,    # 60% random shooting
    skill_ratio=0.3,     # 30% skill-based
    hybrid_ratio=0.1     # 10% hybrid (skill + random)
)

# Sample candidates with context
candidates = mixer.sample(
    latent=latent,
    horizon=10,
    num_candidates=20,
    enemy_prob=0.8,  # High enemy presence
    ammo=30          # Sufficient ammo
)
```

**Strategies:**
- **Random Shooting**: Pure random action sequences
- **Skill-Based**: Using discovered skills/options
- **Hybrid**: Skill prefix + random tail
- **Macro Actions**: Complex behavior sequences

### 5. Macro Actions (Command Pattern)

Macro actions provide complex, reusable behaviors:

```python
from wavejepa.infrastructure.skills.macro_actions import MacroActionFactory

# Create macro actions
macro_actions = MacroActionFactory.create_default_macro_actions()

# Execute macro action
for macro in macro_actions:
    if macro.can_execute(state):
        actions = macro.execute(state)
        break
```

**Available Macros:**
- `StrafeLeftFireMacro` - Strafe left while firing
- `StrafeRightFireMacro` - Strafe right while firing
- `PeekAndFireMacro` - Peek and fire sequence
- `ReloadAndEvadeMacro` - Reload then evade
- `ForwardAdvanceMacro` - Advance forward
- `CoverToCoverMacro` - Move between cover points

### 6. Enhanced Intrinsic Cost

The `DoomIntrinsicCost` provides bounded cost terms:

```python
from wavejepa.domain.intrinsic_cost_doom import DoomIntrinsicCost

# Create intrinsic cost function
ic = DoomIntrinsicCost(
    w_damage=5.0,      # Damage penalty
    w_ammo=0.1,        # Ammo usage penalty
    w_stall=0.01,      # Stagnation penalty
    w_density=0.5,     # Threat density penalty
    w_focus=-0.3,      # Focus reward (negative)
    w_align=0.2        # Aim alignment penalty
)

# Compute cost with heatmap
cost = ic.compute({
    "info": {"health": 100, "ammo": 50},
    "frame_delta": 0.05,
    "heatmap": enemy_heatmap
})
```

**Cost Terms (all bounded [0, 1]):**
- `damage` - Health loss penalty
- `ammo` - Ammo usage penalty
- `stall` - Visual stagnation penalty
- `density` - Threat density penalty
- `focus` - High focus reward
- `align_offset` - Poor aim alignment penalty

## Performance Optimizations

### 1. PyTorch 2.x Optimizations

```python
# Enable optimizations
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

# Use AMP for mixed precision
with torch.autocast(device_type="cuda", dtype=torch.float16):
    # Forward pass
    pass

# Use channels_last for CNNs
x = x.to(memory_format=torch.channels_last, non_blocking=True)

# Compile models (when shapes are stable)
model = torch.compile(model, mode="reduce-overhead")
```

### 2. Caching and Reuse

- **Candidate Caching**: Reuse planning candidates for similar latents
- **Skill Decoding**: Cache tokenized skill decodings
- **MPC Tensors**: Preallocate and reuse candidate tensors

### 3. Parallelism

- **Async Environment Workers**: Batched rollouts
- **Prefetching**: Prefetch next observations while planning
- **CUDA Graphs**: Capture steady planning steps

## Usage Examples

### Basic Setup

```python
from wavejepa.application.superintelligence_agent import SuperintelligenceAgent
from wavejepa.application.events import InMemoryEventBus
from wavejepa.application.goal_manager import HierarchicalGoalManager, GoalFactory
from wavejepa.application.agent_state_machine import FiniteStateMachine

# Create components
event_bus = InMemoryEventBus()
goal_manager = HierarchicalGoalManager()
state_machine = FiniteStateMachine(action_space_size=8)

# Set up scenario
scenario = GoalFactory.create_deadly_corridor_scenario()
goal_manager.set_scenario_goal(scenario)

# Create agent with new components
agent = SuperintelligenceAgent(
    encoder=encoder,
    world_model=world_model,
    intrinsic_cost=intrinsic_cost,
    critic=critic,
    memory=memory,
    planner=planner,
    configurator=configurator,
    config=config,
    event_bus=event_bus,
    goal_manager=goal_manager,
    state_machine=state_machine
)
```

### Running Training

```bash
# Basic training with superintelligence components
python -m wavejepa.cli.train_vizdoom \
    --config examples/config_superintelligence.yaml \
    --scenario deadly_corridor \
    --enable-superintelligence

# Debug superintelligence components
python -m wavejepa.cli.debug_superintelligence \
    --config examples/config_superintelligence.yaml \
    --test-components \
    --test-forward
```

### Configuration

```yaml
# config_superintelligence.yaml
superintelligence:
  enabled: true
  
  # Event bus settings
  event_bus:
    max_history: 1000
    
  # Goal manager settings
  goal_manager:
    scenario: "deadly_corridor"
    
  # State machine settings
  state_machine:
    action_space_size: 8
    
  # Candidate mixer settings
  candidate_mixer:
    random_ratio: 0.6
    skill_ratio: 0.3
    hybrid_ratio: 0.1
    enemy_threshold: 0.5
    ammo_threshold: 10
    
  # Macro actions
  macro_actions:
    enabled: true
    types: ["strafe_left_fire", "strafe_right_fire", "peek_and_fire"]
    
  # Intrinsic cost weights
  intrinsic_cost:
    w_damage: 5.0
    w_ammo: 0.1
    w_stall: 0.01
    w_density: 0.5
    w_focus: -0.3
    w_align: 0.2
```

## Testing

Run the test suite to verify components:

```bash
# Run all superintelligence tests
pytest tests/test_superintelligence_components.py -v

# Run specific test categories
pytest tests/test_superintelligence_components.py::TestEventBus -v
pytest tests/test_superintelligence_components.py::TestGoalManager -v
pytest tests/test_superintelligence_components.py::TestStateMachine -v
```

## Performance Benchmarks

### Target Performance

- **Planning Time**: ≤ 8ms median on RTX 3060 for 128×128×4 inputs
- **GPU Utilization**: ≥90% GPU time in encoder/planner
- **Memory Usage**: Efficient caching with LRU eviction
- **Throughput**: 1000+ steps/second with AMP enabled

### Monitoring

The system provides comprehensive telemetry:

```python
# Log metrics
metrics = {
    "fsm_state": current_state.value,
    "goal_progress": goal_manager.get_progress(),
    "candidate_mix": mixer.get_composition_stats(),
    "intrinsic_cost_breakdown": ic.get_cost_breakdown(),
    "planning_time": planning_time,
    "gpu_memory": torch.cuda.memory_allocated(),
}
```

## Troubleshooting

### Common Issues

1. **High Planning Time**: Check candidate mixer ratios and caching
2. **Poor Performance**: Enable AMP and CUDA optimizations
3. **Memory Issues**: Reduce candidate count or enable LRU caching
4. **State Transitions**: Verify event bus subscriptions and handlers

### Debug Mode

Enable debug logging for detailed component behavior:

```python
import logging
logging.getLogger("wavejepa.application").setLevel(logging.DEBUG)
logging.getLogger("wavejepa.infrastructure").setLevel(logging.DEBUG)
```

## Future Enhancements

1. **Meta-Learning**: LoRA-style adapters for world model
2. **Contrastive Learning**: Self-supervised encoder training
3. **Adversarial Robustness**: PGD attacks and TRADES consistency
4. **Multi-Objective Training**: PCGrad for gradient balancing
5. **Advanced Skills**: Hierarchical option discovery

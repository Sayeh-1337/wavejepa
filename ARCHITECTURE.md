# WaveJEPA Architecture

This document describes the detailed architecture of the WaveJEPA system, including design patterns, component interactions, and key algorithmic details.

## 🏛️ Clean Architecture Overview

WaveJEPA follows Clean Architecture principles with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────────┐
│                    Infrastructure Layer                     │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────┐ │
│  │  Encoders   │ │ World Model │ │  Planner &  │ │   LLM   │ │
│  │ Vector/Conv │ │ Neural CA   │ │   Critic    │ │ Factory │ │
│  │    ViT      │ │    JEPA     │ │  MPC + HDC  │ │Providers│ │
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────┘ │
└─────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────────┐ │
│  │    Agent    │ │   Trainer   │ │  Metrics & Replay      │ │
│  │  (Facade)   │ │ (Training   │ │      Buffer            │ │
│  │             │ │ Coordinator)│ │                        │ │
│  └─────────────┘ └─────────────┘ └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────┐
│                      Domain Layer                           │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────────┐ │
│  │ Interfaces  │ │   HDC       │ │   Intrinsic Costs      │ │
│  │   & Types   │ │  Memory     │ │    (Immutable)         │ │
│  │             │ │             │ │                        │ │
│  └─────────────┘ └─────────────┘ └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 🔄 Component Interactions

### Training Loop
```mermaid
graph TB
    A[Environment] --> B[Agent.act]
    B --> C[Encoder]
    C --> D[Planner]
    D --> E[World Model]
    D --> F[Critic]
    D --> G[HDC Memory]
    E --> D
    F --> D
    G --> D
    D --> H[Action Selection]
    H --> A
    
    A --> I[Replay Buffer]
    I --> J[Trainer]
    J --> K[JEPA Loss]
    J --> L[Critic Loss]
    K --> C
    K --> E
    L --> F
```

### Planning Process
```mermaid
graph LR
    A[Current Latent] --> B[Generate Candidates]
    B --> C[Random Shooting]
    B --> D[HDC Retrieval]
    C --> E[Evaluate Sequences]
    D --> E
    E --> F[World Model Rollout]
    E --> G[Critic Evaluation]
    F --> H[Select Best Action]
    G --> H
```

### LLM Integration (M6)
```mermaid
graph TB
    A[Episode Start] --> B[LLM Controller]
    B --> C[Propose Goals]
    B --> D[Suggest Plan]
    C --> E[Goal Specification]
    D --> F[Plan Sketch]
    F --> G[Plan Hints]
    G --> H[MPC Planner]
    H --> I[Seeded Candidates]
    
    J[Episode End] --> K[LLM Controller]
    K --> L[Critique Episode]
    K --> M[Reweight Preferences]
    L --> N[Failure Analysis]
    M --> O[Safe Preference Δ]
    O --> P[Clamped to pref_max]
    
    Q[Planning Loop] --> R[Replanning Check]
    R --> S{Steps ≥ Interval?}
    S -->|Yes| T[New Plan Hints]
    S -->|No| U[Continue Planning]
    T --> G
```

## 🧠 Core Algorithms

### 1. Neural Cellular Automata World Model

The Neural CA operates on latent grids `z ∈ ℝ^{C×H×W}`:

```python
def ca_step(state, action):
    # 3×3 perception of neighborhoods
    perceived = conv3x3(state)  # → (C*9, H, W)
    
    # Embed action and broadcast spatially  
    action_emb = embed(action)  # → (D,)
    action_spatial = broadcast(action_emb, H, W)  # → (D, H, W)
    
    # Concatenate perception + action
    combined = concat([perceived, action_spatial])  # → (C*9+D, H, W)
    
    # Update rule (1×1 conv = pointwise MLP)
    delta = conv1x1_mlp(combined)  # → (C, H, W)
    
    # Residual update
    return state + delta
```

**Key Properties:**
- Local 3×3 perception preserves spatial structure
- Action integration via spatial broadcasting
- Residual connections for stable training
- Multiple timesteps per action for rich dynamics

### 2. JEPA Loss for Representation Learning

JEPA learns representations by predicting future latents in representation space:

```python
def jepa_loss(encoder, target_encoder, world_model, obs_t, action, obs_t_plus_k):
    # Current representation
    z_t = encoder(obs_t)
    
    # Predict future representation  
    z_pred_t_plus_k = world_model.predict(z_t, action, steps=k)
    
    # Target representation (no gradients)
    with torch.no_grad():
        z_target_t_plus_k = target_encoder(obs_t_plus_k)
    
    # Cosine similarity loss
    pred_norm = F.normalize(z_pred_t_plus_k.flatten())
    target_norm = F.normalize(z_target_t_plus_k.flatten())
    
    loss = 1.0 - torch.dot(pred_norm, target_norm)
    return loss
```

**EMA Target Update:**
```python
def update_target_encoder(encoder, target_encoder, tau=0.99):
    for target_param, param in zip(target_encoder.parameters(), encoder.parameters()):
        target_param.data.mul_(tau).add_(param.data, alpha=1-tau)
```

### 3. HDC Episodic Memory

HDC encodes episodes as hypervectors for similarity-based retrieval:

```python
def encode_episode(latents, actions):
    bound_pairs = []
    for z_t, a_t in zip(latents, actions):
        # Project latent to hypervector
        hv_z = random_projection(z_t.flatten())  # → {-1,+1}^D
        
        # Get action token  
        hv_a = action_codebook[a_t]  # → {-1,+1}^D
        
        # Bind state and action
        bound = hv_z * hv_a  # element-wise multiplication
        bound_pairs.append(bound)
    
    # Bundle episode (majority vote)
    episode_hv = sign(sum(bound_pairs))
    return episode_hv

def retrieve_similar_episodes(query_latent, episodes, top_k=5):
    query_hv = random_projection(query_latent.flatten())
    
    similarities = []
    for episode_hv in episodes:
        sim = cosine_similarity(query_hv, episode_hv)
        similarities.append(sim)
    
    # Return top-k most similar episodes
    top_indices = argsort(similarities)[-top_k:]
    return [episodes[i] for i in top_indices]
```

### 4. MPC Planning with HDC Seeding

The planner combines random shooting with HDC-seeded candidates:

```python
def plan(latent_state, horizon, num_candidates):
    candidates = []
    
    # Random shooting (70%)
    num_random = int(0.7 * num_candidates)
    for _ in range(num_random):
        sequence = [random_action() for _ in range(horizon)]
        candidates.append(sequence)
    
    # HDC seeded (30%)  
    num_hdc = int(0.3 * num_candidates)
    similar_episodes = hdc_memory.retrieve(latent_state, top_k=num_hdc)
    candidates.extend(similar_episodes)
    
    # Evaluate all candidates
    best_value = -inf
    best_sequence = None
    
    for sequence in candidates:
        value = evaluate_sequence(latent_state, sequence)
        if value > best_value:
            best_value = value
            best_sequence = sequence
    
    return best_sequence[0]  # Return first action

def evaluate_sequence(initial_state, actions):
    state = initial_state
    total_value = 0
    
    for i, action in enumerate(actions):
        # World model rollout
        next_state = world_model.predict(state, action)
        
        # Immediate cost
        _, ic = critic(state)
        immediate_value = -ic  # Convert cost to value
        
        # Discount and accumulate
        total_value += (gamma ** i) * immediate_value
        state = next_state
    
    # Terminal value
    terminal_value, _ = critic(state) 
    total_value += (gamma ** len(actions)) * terminal_value
    
    return total_value
```

### 6. LLM Integration via Factory Pattern

The LLM system provides structured guidance while maintaining safety:

```python
class LLMControllerImpl:
    def __init__(self, provider: LLMProvider, pref_max: float):
        self.provider = provider
        self.pref_max = pref_max
    
    def propose_goals(self, task_hint: str, world_summary: Dict) -> GoalSpec:
        """Generate goals and subgoals for episode."""
        response = self.provider.complete(
            system=SYSTEM_GOALS,
            user=f"Task: {task_hint}\nWorld: {world_summary}",
            schema=GOALS_SCHEMA
        )
        return GoalSpec(**response)
    
    def reweight_preferences(self, transcript: List[Dict], 
                           metrics: Dict) -> PreferenceDelta:
        """Adjust preferences with safety clamping."""
        response = self.provider.complete(
            system=SYSTEM_PREFS,
            user=f"Performance: {metrics}\nHistory: {transcript}",
            schema=PREFS_SCHEMA
        )
        
        # Safety clamping
        weight = max(-self.pref_max, min(self.pref_max, response["weight"]))
        return PreferenceDelta(weight=weight, rationale=response["rationale"])
```

#### Plan Hint Integration

Plan hints bias candidate generation in MPC:

```python
def _generate_candidates(self, latent, horizon, num_candidates):
    candidates = []
    
    # 25-50% hint-based candidates if available
    if self.plan_hints:
        hint_ratio = 0.3
        num_hint = int(num_candidates * hint_ratio)
        hint_candidates = self._generate_hint_candidates(horizon, num_hint)
        candidates.extend(hint_candidates)
    
    # Remaining candidates from random + HDC
    remaining = num_candidates - len(candidates)
    return candidates[:num_candidates]
```

#### Safety Mechanisms

1. **Preference Clamping**: All weight deltas bounded by `[-pref_max, pref_max]`
2. **Immutable IC Preservation**: LLM cannot override safety intrinsic costs  
3. **Fallback Behavior**: Safe defaults when provider fails
4. **Schema Validation**: Structured outputs with JSON schema validation

## 🎨 Design Patterns

### 1. Strategy Pattern
Different strategies for encoding, planning, and cost computation:

```python
class EncoderStrategy(Protocol):
    def encode(self, observation) -> LatentGrid: ...

class VectorEncoder(EncoderStrategy): ...
class ConvEncoder(EncoderStrategy): ...  
class ViTEncoder(EncoderStrategy): ...

class PlanningStrategy(Protocol):
    def generate_candidates(self, state, horizon, num) -> List[ActionSequence]: ...

class RandomShootingStrategy(PlanningStrategy): ...
class CEMStrategy(PlanningStrategy): ...
```

### 2. Factory Pattern
Create components based on configuration:

```python
class EncoderFactory:
    @staticmethod
    def create(config: PerceptionConfig) -> Encoder:
        if config.encoder_type == "linear":
            return LinearVectorEncoder(config)
        elif config.encoder_type == "conv":
            return ConvEncoder(config)
        # ...

class IntrinsicCostFactory:
    @staticmethod  
    def create(cost_type: str, config: dict) -> IntrinsicCost:
        if cost_type == "cartpole":
            return CartPoleIntrinsicCost(**config)
        # ...
```

### 3. Facade Pattern
Agent provides simplified interface to complex subsystems:

```python
class Agent:
    def __init__(self, encoder, world_model, critic, planner, memory, ...):
        self.encoder = encoder
        self.world_model = world_model  
        self.critic = critic
        self.planner = planner
        self.memory = memory
    
    def act(self, observation) -> Action:
        # Orchestrate all components
        latent = self.encoder.encode(observation)
        action = self.planner.propose(latent)
        return action
```

### 4. Template Method Pattern
Training loop with extension points:

```python
class Trainer:
    def train(self):
        self.setup()
        for episode in range(max_episodes):
            self.run_episode()
            if episode % train_interval == 0:
                self.train_models()
            if episode % checkpoint_interval == 0:
                self.save_checkpoint()
        self.cleanup()
    
    def run_episode(self):  # Template method
        self.reset_episode()
        while not done:
            action = self.agent.act(obs)
            obs, reward, done = self.env.step(action)
            self.store_experience(obs, action, reward)
        self.end_episode()
```

## 🔧 Key Interfaces

### Core Domain Interfaces

```python
class Encoder(Protocol):
    def encode(self, observation: Observation) -> LatentGrid: ...
    @property
    def output_shape(self) -> Tuple[int, int, int]: ...

class WorldModel(Protocol):  
    def predict(self, latent: LatentGrid, action: Action, steps: int = 1) -> LatentGrid: ...
    def rollout(self, latent: LatentGrid, actions: ActionSequence) -> List[LatentGrid]: ...

class Critic(Protocol):
    def value(self, latent: LatentGrid) -> Value: ...
    def immediate_ic(self, latent: LatentGrid) -> IntrinsicCost: ...

class Memory(Protocol):
    def add_episode(self, latents: List[LatentGrid], actions: ActionSequence) -> None: ...
    def retrieve(self, latent: LatentGrid, horizon: int, top_k: int) -> List[ActionSequence]: ...

class Planner(Protocol):
    def propose(self, latent: LatentGrid) -> Action: ...
    def plan(self, latent: LatentGrid, horizon: int, num_candidates: int) -> ActionSequence: ...
```

## 📊 Data Flow

### 1. Perception Pipeline
```
Raw Observation → Modality Adapter → Encoder → Latent Grid (C×H×W)
```

### 2. Planning Pipeline  
```
Latent Grid → Candidate Generation → Model Rollouts → Value Evaluation → Action Selection
```

### 3. Learning Pipeline
```
Experience → Replay Buffer → Batch Sampling → Loss Computation → Parameter Updates
```

## 🚀 Performance Considerations

### Memory Efficiency
- **Latent Grids**: Compact spatial representations vs. flat vectors
- **HDC Memory**: Binary hypervectors reduce storage requirements  
- **Replay Buffer**: Circular buffer with configurable capacity

### Computational Efficiency  
- **Neural CA**: Local 3×3 operations parallelize well
- **Planning**: Batched candidate evaluation when possible
- **HDC Operations**: Fast binary vector operations

### Scalability
- **Modular Design**: Easy to swap components
- **Configuration-Driven**: No hard-coded hyperparameters
- **Device Agnostic**: CPU/GPU compatibility throughout

## 🔍 Debugging & Monitoring

### Metrics Tracking
- Real-time performance metrics with EMA and windowed statistics
- Structured logging with Rich for readable output  
- CSV export for analysis and plotting

### Diagnostic Tools
- Component state inspection via `get_diagnostics()`
- Memory usage tracking for HDC and replay buffers
- Planning visualization (candidate distributions, value landscapes)

---

This architecture enables WaveJEPA to be both research-friendly (modular, extensible) and production-ready (robust, well-tested, configurable).

# WaveJEPA: Universal Agent with H-JEPA and Neural Cellular Automata

WaveJEPA is a production-grade implementation of a universal agent that combines:

- **H-JEPA-style latent world modeling** with EMA target encoders and cosine distance loss
- **Neural Cellular Automata (CA)** for latent dynamics over grids 
- **Immutable intrinsic cost functions** for task specification
- **Value critics** for immediate and long-horizon value estimation  
- **HDC (Hyperdimensional Computing)** episodic memory for planning
- **Model Predictive Control (MPC)** with random shooting and optional CEM
- **Modality adapters** supporting VECTOR, VISION, AUDIO, and 1D signals
- **LLM Integration (Factory)** for high-level guidance and preference learning

## 🏗️ Architecture

WaveJEPA follows **Clean Architecture** principles with three layers:

```
Domain Layer (Business Logic)
├── Types & Interfaces
├── Intrinsic Cost Functions  
├── HDC Memory
└── Planning Strategies

Application Layer (Orchestration)  
├── Agent (Facade)
├── Trainer
├── Replay Buffer
├── Metrics Tracking
└── Adaptive Configurator

Infrastructure Layer (Implementations)
├── Encoders (Vector/Conv/ViT)
├── Neural CA World Model
├── JEPA Loss & EMA Target  
├── Value Critic
├── MPC Planner
├── LLM Providers (Offline/OpenAI/Replay)
└── Environment Wrappers
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Sayeh-1337/wavejepa.git
cd wavejepa

# Install with conda (recommended)
conda env create -f environment.yml
conda activate wavejepa

# Or install with pip
pip install -e ".[dev]"
```

## 💾 Memory Optimization

WaveJEPA includes comprehensive memory optimization features to prevent hanging during training, especially for vision-based tasks like VizDoom. These features automatically manage memory usage and adapt to your hardware capabilities.

### Memory Optimization Features

#### 1. **Real-time Memory Monitoring**
- Tracks RAM and GPU memory usage in real-time
- Configurable monitoring intervals
- Automatic memory clearing when thresholds are exceeded

#### 2. **Dynamic Batch Size Optimization**
- Automatically adjusts batch size based on available GPU memory
- Estimates optimal batch size for given hardware configuration
- Prevents out-of-memory errors

#### 3. **Gradient Accumulation**
- Processes smaller batches and accumulates gradients
- Simulates larger batch sizes with lower memory usage
- Configurable accumulation steps

#### 4. **Chunked Processing**
- Processes training data in smaller chunks (16 samples at a time)
- Reduces peak memory usage during training
- Automatically clears intermediate tensors

#### 5. **Automatic Memory Clearing**
- Clears memory when usage exceeds thresholds (80% RAM, 8GB GPU)
- Runs garbage collection and CUDA cache clearing
- Triggers at configurable intervals

#### 6. **PyTorch Memory Optimizations**
- Enables memory-efficient PyTorch operations
- Uses TF32 for faster computation on modern GPUs
- Optimizes CUDA operations

### Usage Examples

#### **Memory-Optimized Training (Recommended)**
```bash
# Use memory-optimized configuration
python -m wavejepa.cli.train_vizdoom --config examples/config_vizdoom_memory_optimized.yaml --render

# Or enable memory optimization manually
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --memory-monitor-interval 1000 \
    --gradient-accumulation-steps 2 \
    --render
```

#### **Low Memory Hardware (8GB RAM, 4GB GPU)**
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 8 \
    --img-size 48 \
    --stack 3 \
    --gradient-accumulation-steps 4 \
    --memory-monitor-interval 500 \
    --render
```

#### **Medium Memory Hardware (16GB RAM, 8GB GPU)**
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 16 \
    --img-size 64 \
    --stack 4 \
    --gradient-accumulation-steps 2 \
    --memory-monitor-interval 1000 \
    --render
```

#### **High Memory Hardware (32GB+ RAM, 12GB+ GPU)**
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 32 \
    --img-size 96 \
    --stack 4 \
    --memory-monitor-interval 2000 \
    --render
```

### Memory Optimization Configuration

#### **Command Line Flags**
```bash
# Enable memory optimization
--enable-memory-optimization

# Memory monitoring interval (steps)
--memory-monitor-interval 1000

# Gradient accumulation steps
--gradient-accumulation-steps 2

# Batch size (will be optimized if memory optimization is enabled)
--batch-size 32

# Image size (smaller = less memory)
--img-size 64

# Frame stack (smaller = less memory)
--stack 4
```

#### **Memory-Optimized Configuration File**
```bash
# Use the provided memory-optimized configuration
python -m wavejepa.cli.train_vizdoom --config examples/config_vizdoom_memory_optimized.yaml --render
```

This configuration includes:
- Reduced image size (64x64 instead of 96x96)
- Smaller batch size (16 instead of 64)
- Disabled memory-intensive features (monitors, skills, LLM)
- Reduced model dimensions
- Shorter episodes and planning horizons

### Memory Monitoring Output

The training script provides real-time memory usage information:

```
[blue]Memory usage at step 1000: {'ram_used_gb': 4.2, 'ram_percent': 65.3, 'gpu_allocated_gb': 3.1, 'gpu_reserved_gb': 4.5}
[blue]Memory: RAM 4.2GB, GPU 3.1GB
```

### Troubleshooting Memory Issues

#### **Out of Memory (OOM) Errors**
```bash
# Reduce batch size
--batch-size 8

# Use gradient accumulation
--gradient-accumulation-steps 4

# Reduce image size
--img-size 48

# Use memory-optimized config
--config examples/config_vizdoom_memory_optimized.yaml
```

#### **System Hanging**
```bash
# Enable memory monitoring
--enable-memory-optimization --memory-monitor-interval 500

# Reduce replay buffer size
--buffer-size 25000

# Use CPU if GPU memory is insufficient
--device cpu
```

#### **Slow Training**
```bash
# Increase gradient accumulation
--gradient-accumulation-steps 8

# Reduce training frequency
--train-interval 20

# Use smaller models
--encoder conv  # Instead of vit
```

### Memory Optimization Best Practices

1. **Start Small**: Begin with the memory-optimized configuration and gradually increase parameters
2. **Monitor Memory**: Always enable memory monitoring during development
3. **Use Gradient Accumulation**: For large effective batch sizes with small memory footprint
4. **Clear Memory Regularly**: Let the automatic clearing handle memory management
5. **Profile Memory**: Use the memory monitoring to identify bottlenecks

For detailed memory optimization documentation, see [MEMORY_OPTIMIZATION.md](MEMORY_OPTIMIZATION.md).

### Training on CartPole

```bash
# Train with default configuration
make run

# Or directly with Python
python -m wavejepa.cli.train --config examples/config_cartpole.yaml

# Enable CEM planning
python -m wavejepa.cli.train --config examples/config_cartpole.yaml --planner.cem_enabled=true
```

### Training on VizDoom

WaveJEPA supports vision-based training on VizDoom environments with comprehensive memory optimization:

```bash
# Install VizDoom (required for vision training)
pip install vizdoom

# 🚨 IMPORTANT: Use memory optimization for VizDoom training to prevent hanging
# Recommended: Start with memory-optimized configuration
python -m wavejepa.cli.train_vizdoom --config examples/config_vizdoom_memory_optimized.yaml --render

# Train on VizDoom basic scenario with memory optimization
python -m wavejepa.cli.train_vizdoom --steps 100000 --enable-memory-optimization --render

# Train with custom configuration and memory optimization
python -m wavejepa.cli.train_vizdoom \
    --steps 200000 \
    --encoder conv \
    --img-size 96 \
    --stack 4 \
    --horizon 8 \
    --batch-size 64 \
    --enable-memory-optimization \
    --memory-monitor-interval 1000 \
    --render

# Train with ViT encoder and memory optimization
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 112 \
    --stack 4 \
    --enable-memory-optimization \
    --render

# Train with ViT encoder and custom configuration (memory optimized)
python -m wavejepa.cli.train_vizdoom --steps 20000 \
    --encoder vit --img-size 128 --stack 4 \ 
    --vit-dim 256 --vit-depth 6 \
    --vit-heads 6 --patch 16 \
    --enable-memory-optimization \
    --memory-monitor-interval 1000 \
    --render

# Train with LLM guidance enabled and memory optimization
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 96 \
    --patch 16 \
    --vit-dim 256 \
    --vit-depth 6 \
    --vit-heads 8 \
    --steps 100000 \
    --batch-size 32 \
    --lr 3e-4 \
    --warmup-steps 2000 \
    --scenario basic \
    --output-dir outputs/vizdoom_vit_experiment \
    --llm-enabled \
    --llm-provider offline_testing \
    --enable-memory-optimization \
    --memory-monitor-interval 1000 \
    --render



# Use configuration file
python -m wavejepa.cli.train --config examples/config_vizdoom.yaml

### VizDoom CLI Features

The VizDoom training CLI supports extensive command-line configuration:

#### Available Scenarios

WaveJEPA supports all official ViZDoom scenarios. Use the scenario name (without `.wad` extension) in the `--scenario` flag:

| Scenario Name | Description | Controls | Difficulty |
|---------------|-------------|----------|------------|
| `basic` | Shoot the single monster - intro scenario | Move + Attack | Easy |
| `deadly_corridor` | Run corridor to reach vest, survive under fire | Full movement + Attack | Medium |
| `deathmatch` | Open arena, survive and rack up kills | Full movement + Attack | Hard |
| `defend_center` | Stand center and fend off surrounding enemies | Turn + Attack | Medium |
| `defend_the_line` | Defend along a line vs. melee + shooters | Move + Turn + Attack | Medium |
| `health_gathering` | Survive on toxic floor by grabbing medkits | Full movement (no attack) | Medium |
| `health_gathering_supreme` | Advanced health gathering with complex layout | Full movement (no attack) | Hard |
| `my_way_home` | Navigation/maze to reach the armor | Full movement (no attack) | Medium |
| `predict_position` | Single rocket; time the shot on a moving target | Turn + Attack | Hard |
| `take_cover` | Dodge incoming fireballs; only lateral moves | Movement only (no attack) | Medium |

**Note**: The scenario names in WaveJEPA match the official ViZDoom scenario names (without the `.wad` extension). The system automatically handles the correct WAD file mapping.

#### LLM Integration Flags
```bash
# Enable LLM guidance
--llm-enabled                    # Enable LLM integration
--llm-provider offline_testing   # Provider: offline_testing, openai, replay
--llm-replanning-interval 50     # Steps between LLM replanning
--llm-pref-max 0.3              # Maximum preference weight adjustment
--llm-temperature 0.2           # LLM sampling temperature
--llm-model gpt-4o-mini         # Model name for API providers
--llm-max-retries 3             # Maximum API retry attempts
--llm-replay-dir llm_replays    # Directory for replay files
```

#### Rendering and Visualization
```bash
--render                        # Show Doom window during training
--enable-monitors               # Enable health/ammo/enemy monitoring
--monitor-weight 0.1           # Weight for monitoring loss
```

#### Action Space Configuration
```bash
--multi-binary                  # Use multi-binary action space (7 buttons)
--n-buttons 7                   # Number of buttons for multi-binary mode
```

#### Complete Example with All Features
```bash
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 96 \
    --patch 16 \
    --vit-dim 256 \
    --vit-depth 6 \
    --vit-heads 8 \
    --steps 100000 \
    --batch-size 32 \
    --lr 3e-4 \
    --warmup-steps 2000 \
    --scenario basic \
    --output-dir outputs/vizdoom_vit_experiment \
    --llm-enabled \
    --llm-provider offline_testing \
    --llm-replanning-interval 50 \
    --llm-pref-max 0.3 \
    --llm-temperature 0.2 \
    --render \
    --multi-binary \
    --enable-monitors \
    --monitor-weight 0.1
```
```

## Advanced ViT Configuration
**For larger ViT models:**
```bash
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 224 \
    --patch 16 \
    --vit-dim 768 \
    --vit-depth 12 \
    --vit-heads 12 \
    --steps 500000 \
    --batch-size 16 \
    --lr 5e-5 \
    --warmup-steps 10000 \
    --scenario basic \
    --device cuda \
    --output-dir outputs/vizdoom_vit_base
```

**Key Considerations:**

1- **Memory Usage**: ViT uses more memory than conv encoders
- Reduce --batch-size for larger ViT models
- Use smaller --img-size if memory constrained

2- Grid Dimensions:
- Grid size = img_size / patch_size
- For 128x128 input with 16x16 patches = 8x8 grid
- For 96x96 input with 16x16 patches = 6x6 grid

3- Training Time: ViT models typically need:
- Longer warmup: --warmup-steps 5000+
- Lower learning rates: --lr 1e-4 or lower
- More training steps for convergence

4- Scenarios Available (Official ViZDoom Scenarios):
- `basic` - Shoot the single monster (recommended for testing)
- `deadly_corridor` - Run corridor to reach vest, survive under fire
- `deathmatch` - Open arena, survive and rack up kills
- `defend_center` - Stand center and fend off surrounding enemies
- `defend_the_line` - Defend along a line vs. melee + shooters
- `health_gathering` - Survive on toxic floor by grabbing medkits
- `health_gathering_supreme` - Advanced health gathering with complex layout
- `my_way_home` - Navigation/maze to reach the armor
- `predict_position` - Single rocket; time the shot on a moving target
- `take_cover` - Dodge incoming fireballs; only lateral moves

**Example Full Command:**
```bash
# Activate environment first
conda activate wave-ai

# Run ViT training
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 96 \
    --patch 16 \
    --vit-dim 256 \
    --vit-depth 6 \
    --vit-heads 8 \
    --steps 100000 \
    --batch-size 32 \
    --lr 3e-4 \
    --warmup-steps 2000 \
    --scenario basic \
    --device auto \
    --log-interval 1000 \
    --checkpoint-interval 10000 \
    --multi-binary --enable-monitors \ # for Multi-Binary Actions: Full 7-button DOOM control with mutual exclusions Monitoring: Health/ammo/enemy detection for better situational awareness
    --output-dir outputs/vizdoom_vit_experiment
```


**VizDoom Features:**
- **Vision Pipeline**: Automatic frame stacking and preprocessing
- **Pixel Replay Buffer**: Memory-efficient uint8 storage  
- **DOOM Intrinsic Cost**: Survival-based cost function (damage, ammo, stagnation)
- **Frame Adapter**: Handles grayscale/RGB conversion and resizing
- **Multiple Scenarios**: Support for different VizDoom scenarios
- **LLM Integration**: High-level guidance and preference learning with configurable providers
- **Visual Rendering**: Optional Doom window display during training with `--render` flag
- **Multi-binary Actions**: Full 7-button DOOM control with mutual exclusions
- **Monitoring Heads**: Health/ammo/enemy detection for better situational awareness

### Development Workflow

```bash
# Code formatting and linting
make format
make lint

# Type checking  
make typecheck

# Run tests
make test

# Full development check
make check
```

## 📊 Algorithm Overview

### 1. Perception & Encoding
- **Vector Encoder**: MLP for state-based observations (CartPole)
- **Conv Encoder**: CNN for visual observations (VizDoom)
- **ViT Encoder**: Vision Transformer for complex visual scenes
- **Vision Adapter**: Frame stacking and preprocessing for pixel inputs
- **Modality Adapters**: Standardize inputs to common tensor format

### 2. World Modeling (Neural CA + JEPA)
- **Neural CA**: 3×3 perception kernel + 1×1 update MLP with action integration
- **JEPA Loss**: Cosine distance between predicted and EMA target latents
- **Multi-step Prediction**: Train on horizons [1, 2, 4] simultaneously
- **🆕 Ensemble CA (M2)**: Multiple CA models with uncertainty quantification
- **🆕 Multi-Scale CA (M3)**: Pyramid CA with coarse→base→fine interactions

### 3. Value Learning
- **Critic Network**: Predicts discounted value and immediate intrinsic cost
- **TD Learning**: Temporal difference updates with immutable intrinsic cost targets
- **Dual Heads**: Separate outputs for value estimation and cost prediction

## 🆕 New Implementation Instructions

### Core Components Implemented

The following components have been successfully implemented and tested:

#### Domain Layer
- **Interfaces** (`wavejepa/domain/interfaces.py`): Core protocols for Policy, CoreRNN, and domain types
- **Events** (`wavejepa/domain/events.py`): Domain events system with BaseEvent and specific event types
- **Goals** (`wavejepa/domain/goals.py`): Goal management with abstract Goal interface and concrete implementations

#### Application Layer
- **FSM** (`wavejepa/application/fsm.py`): Finite state machine for agent behavior management
- **Goal Manager** (`wavejepa/application/goal_manager.py`): Concrete goal management implementation
- **Orchestration**:
  - **Checkpointing** (`wavejepa/application/orchestration/checkpointing.py`): Model registry and checkpoint management
  - **Metrics** (`wavejepa/application/orchestration/metrics.py`): JSONL logging and evaluation aggregation
  - **Promoter** (`wavejepa/application/orchestration/promoter.py`): Promotion gates and model advancement
- **Pipelines** (`wavejepa/application/pipelines/run_sequence.py`): 4-phase curriculum orchestrator

#### Infrastructure Layer
- **Perception** (`wavejepa/infrastructure/perception/impala_encoder.py`): IMPALA CNN encoder with RNN integration
- **Policy** (`wavejepa/infrastructure/policy/actor_critic.py`): Actor-critic policy for discrete and multi-binary actions
- **RNN** (`wavejepa/infrastructure/rnn/core_lstm.py`): LSTM/GRU cores with hidden state management
- **Costs** (`wavejepa/infrastructure/costs/intrinsic_cost_doom.py`): DOOM-specific intrinsic cost functions
- **Planner** (`wavejepa/infrastructure/planner/candidate_mixer.py`): Candidate action mixing with adaptive ratios

#### CLI Scripts
- **Phase A** (`wavejepa/cli/train_phase_a_appo.py`): APPO pixel policy bootstrap trainer
- **Phase B** (`wavejepa/cli/train_phase_b_jepa.py`): JEPA/Neural-CA pretrain trainer
- **Phase C** (`wavejepa/cli/train_phase_c_hybrid.py`): Hybrid joint training
- **Phase D** (`wavejepa/cli/train_phase_d_superintelligence.py`): Superintelligence training
- **Evaluation** (`wavejepa/cli/eval_suite.py`): Offline evaluation suite
- **Export** (`wavejepa/cli/export_inference.py`): TorchScript/ONNX export
- **Production** (`wavejepa/cli/play_doom_headless.py`): Headless DOOM runner

#### Configuration Files
- **Main Config** (`examples/config_doom_hybrid.yaml`): Comprehensive hybrid agent configuration
- **Phase Configs** (`examples/config_doom_phase_*.yaml`): Phase-specific configurations
- **Evaluation** (`examples/eval_scenarios.yaml`): Evaluation scenarios and criteria

#### Test Suite
- **FSM Tests** (`tests/test_fsm.py`): Finite state machine behavior tests
- **Cost Tests** (`tests/test_intrinsic_costs.py`): Intrinsic cost function tests
- **Mixer Tests** (`tests/test_candidate_mixer.py`): Candidate mixing logic tests
- **Shape Tests** (`tests/test_policy_encoder_shapes.py`): Model input/output shape validation
- **Checkpointing Tests** (`tests/test_checkpointing.py`): Checkpoint management tests
- **Evaluation Tests** (`tests/test_eval_suite.py`): Evaluation suite functionality tests

### Key Features Implemented

#### 1. Hybrid Control Architecture
- **Mode-1 Reactive**: IMPALA CNN + LSTM + Actor-Critic for fast responses
- **Mode-2 Planning**: JEPA + Neural-CA + MPC for strategic planning
- **Hybrid Gate**: Uncertainty-based switching between modes
- **Gradient Balancing**: PCGrad/GradNorm for multi-objective training

#### 2. Superintelligence Modules
- **Skills as Options**: Hierarchical skill learning (16 skills, 64-dim embeddings)
- **Meta-Adapters**: LoRA-style adaptation (8 adapters, 128-dim)
- **Adversarial Robustness**: PGD attacks, TRADES defense, domain randomization

#### 3. Training Pipeline
- **4-Phase Curriculum**: A→B→C→D with promotion gates
- **Checkpointing**: Best model tracking, resume capability, pruning
- **Metrics**: JSONL logging, evaluation aggregation, promotion criteria
- **Export**: TorchScript/ONNX for production deployment

#### 4. Performance Optimizations
- **AMP**: Automatic mixed precision training
- **Memory**: channels_last format, pin_memory, non_blocking transfers
- **Compilation**: torch.compile for model optimization
- **Batching**: GPU-first batching with frame-skip and action-repeat

### Testing Status

All core components have been tested and verified:

```bash
# Run all tests (all passing)
python -m pytest tests/test_fsm.py tests/test_intrinsic_costs.py tests/test_candidate_mixer.py tests/test_policy_encoder_shapes.py -v

# Run infrastructure tests
python -m pytest tests/test_checkpointing.py tests/test_eval_suite.py -v
```

### Production Readiness

The implementation includes:
- **Model Registry**: Best checkpoint tracking and model versioning
- **Promotion Gates**: Criteria-based advancement through training phases
- **Export Pipeline**: TorchScript/ONNX for efficient inference
- **Headless Runner**: Production deployment with minimal dependencies
- **Model Cards**: Signed metadata for exported models

### Next Steps

The following components are ready for integration:
1. **ViZDoom Environment Adapter**: Connect to actual DOOM environment
2. **Meta Neural-CA**: Advanced world model with LoRA adapters
3. **Contrastive Encoder**: InfoNCE/VICReg for representation learning
4. **Hierarchical Skills**: Options/macro-actions implementation
5. **Adversarial Evaluator**: Robustness testing framework

### Usage Examples

#### Quick Training Start
```bash
# Start complete curriculum
python -m wavejepa.application.pipelines.run_sequence --run_id "my_run" --device "cuda"

# Monitor progress
tail -f artifacts/my_run/logs/curriculum_*.log

# Check promotion status
cat artifacts/my_run/curriculum_report.json
```

#### Production Deployment
```bash
# Export trained model
python wavejepa/cli/export_inference.py --checkpoint_dir "artifacts/my_run/phase_D/checkpoints" --export_dir "production"

# Run headless DOOM
python wavejepa/cli/play_doom_headless.py --scenario "basic" --exports_dir "production" --episodes 100
```


- **🆕 Preference Learning (M5)**: Safety-preserving preference tuning

### 4. Planning (MPC)
- **Candidate Generation**: Mix of random shooting + HDC memory retrieval
- **Model Rollouts**: Use Neural CA for latent-space trajectory evaluation
- **Action Selection**: Choose first action of highest-value sequence
- **🆕 CEM Refinement (M1)**: Cross-entropy method with HDC-seeded elites
- **🆕 Uncertainty Penalties (M2)**: Penalize high-uncertainty rollouts
- **🆕 Skills Integration (M4)**: Hierarchical planning with learned skills

### 5. Memory (HDC)
- **Hypervector Encoding**: Random projection of latent states  
- **Binding & Bundling**: Associate states with actions via HDC operations
- **Episode Storage**: Bundle state-action pairs into episode representations
- **Similarity Retrieval**: Cosine similarity for planning seed candidates
- **🆕 Skill Library (M4)**: Extract and reuse action subsequences

## 🔬 Milestones M1-M5 Features

### M1: CEM/MPPI Planning
Advanced planning with Cross-Entropy Method:
- HDC-seeded candidate initialization
- Elite-based distribution refinement  
- Iterative improvement over multiple rounds
- Backward-compatible with existing random shooting

### M2: CA Ensemble & Uncertainty
Uncertainty quantification for robust planning:
- Ensemble of Neural CA models with diversity
- Mean and standard deviation predictions
- Uncertainty-aware planning penalties
- Configurable ensemble size and uncertainty weighting

### M3: Multi-Scale Latent Fields & Multi-Δ JEPA
Hierarchical representation learning:
- Coarse, base, and fine-scale latent processing
- Cross-scale residual connections
- Multi-delta JEPA training (Δ ∈ {1,2,4,8})
- Pyramid CA with scale-specific dynamics

### M4: Skills/Options + Skill Planner
Hierarchical action abstractions:
- Automatic skill extraction from episodes
- Frequency-based skill curation
- Mixed skill/primitive planning
- Configurable skill usage probability

### M5: Preference-Tuned Cost (Safety-Preserving)
Human preference integration:
- Learned preference head with Bradley-Terry training
- Safety-preserving cost modification
- Immutable intrinsic cost lower bounds
- Pairwise trajectory comparison learning

## 🎯 Configuration

All components are configurable via YAML/TOML files:

```yaml
# Grid configuration
grid:
  channels: 32
  height: 8  
  width: 8

# Perception  
perception:
  modality: "vector"  # vector | vision | audio | signal
  encoder_type: "mlp"  # linear | mlp | conv | vit
  input_dim: 4
  hidden_dims: [128, 256]

# World model
world_model:
  ca_steps: 3
  ema_tau: 0.99
  prediction_steps: [1, 2, 4]
  ensemble: 1  # M2: Number of CA models (>1 for ensemble)

# Planning
planner:
  horizon: 10
  num_candidates: 100
  # M1: CEM parameters
  use_cem: false
  cem_elite_frac: 0.2
  cem_iters: 2
  # M2: Uncertainty penalty
  lambda_uncert: 0.0
  # M4: Skills
  use_skills: false
  skill_len: 6
  max_skills: 64
  p_use_skill: 0.5
  random_ratio: 0.7
  hdc_ratio: 0.3

# Training
training:
  # M3: Multi-scale JEPA
  multi_scale: false
  jepa_deltas: [1, 2, 4, 8]
  # M5: Preference learning  
  pref_weight: 0.0
  ic_margin_frac: 0.1
```

See `examples/` for complete configuration examples.

## 🧪 Testing

WaveJEPA includes comprehensive tests:

```bash
# Run all tests
pytest tests/ -v

# Test with coverage
pytest tests/ --cov=wavejepa --cov-report=html

# Run specific test
pytest tests/test_agent_cartpole.py -v
```

Test coverage includes:
- Unit tests for HDC, Neural CA, JEPA loss, critic, planner
- Integration test on CartPole environment
- VizDoom environment wrapper tests
- Vision adapter and pixel replay buffer tests  
- Modality adapter tests
- Configuration validation tests

## 📈 Results & Metrics

Training metrics are automatically tracked and saved:

```bash
# View training progress
tail -f outputs/training_metrics.csv

# Tensorboard-style logging (planned)
tensorboard --logdir outputs/logs
```

Key metrics:
- Episode reward and length
- Intrinsic cost (angle/position penalties for CartPole, survival costs for VizDoom)
- Planning time and efficiency
- World model prediction accuracy (JEPA loss)
- Value estimation error (critic loss)
- Frame processing and vision pipeline performance

## 🔧 Extending WaveJEPA

### Adding New Environments

```python
from wavejepa.domain.interfaces import Environment

class MyEnvironment(Environment):
    def reset(self) -> Observation: ...
    def step(self, action) -> tuple: ...
    # Implement interface methods
```

### Custom Intrinsic Costs

```python  
from wavejepa.domain.intrinsic_cost import BaseIntrinsicCost

class MyIntrinsicCost(BaseIntrinsicCost):
    def compute(self, observation) -> float:
        # Define task-specific cost
        return cost_value
```

### New Modalities

```python
from wavejepa.domain.interfaces import ModalityAdapter

class AudioAdapter(ModalityAdapter):
    def adapt(self, raw_audio) -> torch.Tensor:
        # Convert audio to mel spectrogram
        return mel_spectrogram
```

## 📚 Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)**: Detailed design and class diagrams
- **[CONTRIBUTING.md](CONTRIBUTING.md)**: Development guidelines  
- **[examples/](examples/)**: Configuration examples and tutorials
- **API Documentation**: Generated with Sphinx (planned)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Key areas for contribution:
- New environment wrappers (Atari, MuJoCo, etc.)
- Additional modality adapters (audio, multi-modal)
- Planning strategy implementations (CEM, MCTS)
- Vision encoder improvements (ResNet, EfficientNet)
- Performance optimizations
- Documentation improvements

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **JEPA**: Joint Embedding Predictive Architecture (LeCun et al.)
- **Neural CA**: Neural Cellular Automata (Mordvintsev et al.)  
- **HDC**: Hyperdimensional Computing (Kanerva, Rahimi et al.)
- **Clean Architecture**: Robert C. Martin

## 📞 Contact

- **Issues**: [GitHub Issues](https://github.com/Sayeh-1337/wavejepa/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Sayeh-1337/wavejepa/discussions)
- **Email**: mu.elsayeh@gmail.com

---

## ✅ Acceptance Criteria (M1-M5 Implementation)

All milestone features have been successfully implemented and are ready for testing:

### 1. Default CartPole Unchanged
```bash
python -m wavejepa.cli.train --config examples/config_cartpole.yaml
```
Runs with all M1-M5 features disabled by default, maintaining backward compatibility.

### 2. M1: CEM Planning
```bash
python -m wavejepa.cli.train --planner.use_cem=true --planner.cem_iters=2 --planner.cem_elite_frac=0.2
```
Enables HDC-seeded CEM with iterative refinement and elite selection.

### 3. M2: Ensemble + Uncertainty Penalty
```bash
python -m wavejepa.cli.train --world_model.ensemble=3 --planner.lambda_uncert=0.1
```
Uses 3-model ensemble with uncertainty penalties during planning.

### 4. M3: Multi-Scale + Multi-Δ JEPA
```bash
python -m wavejepa.cli.train --training.multi_scale=true --training.jepa_deltas '[1,2,4,8]'
```
Enables pyramid CA with multi-scale latent processing and multi-delta JEPA training.

### 5. M4: Skills-Based Planning
```bash
python -m wavejepa.cli.train --planner.use_skills=true --planner.skill_len=6 --planner.max_skills=64 --planner.p_use_skill=0.5
```
Extracts skills from episodes and uses them in hierarchical planning.

### 6. M5: Preference Learning
```bash
python -m wavejepa.cli.train --training.pref_weight=0.2 --training.ic_margin_frac=0.1
```
Enables preference-tuned cost while preserving intrinsic cost safety bounds.

### 7. Combined Features Example
```bash
python -m wavejepa.cli.train \
    --planner.use_cem=true \
    --world_model.ensemble=2 \
    --planner.lambda_uncert=0.05 \
    --planner.use_skills=true \
    --training.pref_weight=0.1
```
Demonstrates multiple milestones working together.

## 🤖 LLM Integration (Factory Pattern)

WaveJEPA supports optional LLM integration for high-level guidance and preference learning. The system ships with three providers:

| Provider | Network | Deterministic | Use Case |
|----------|---------|---------------|----------|
| **OfflineTestingProvider** | No | Yes | CI, unit tests, reproducible results |
| **OpenAIProvider** | Yes | No | Real guidance with OpenAI API |
| **ReplayProvider** | No | Yes | Reproduce integration scenarios |

### Quick Start Examples

#### Default (LLM disabled)
```bash
python -m wavejepa.cli.train --config examples/config_cartpole.yaml
```
Runs unchanged with no LLM guidance.

#### Offline Testing Provider
```bash
python -m wavejepa.cli.train \
    --llm.enabled true \
    --llm.provider offline_testing \
    --llm.replanning-interval 50
```
Enables deterministic LLM guidance for testing.

#### OpenAI Provider
```bash
export OPENAI_API_KEY="your-api-key"
python -m wavejepa.cli.train \
    --llm.enabled true \
    --llm.provider openai \
    --llm.temperature 0.3 \
    --llm.pref-max 0.2
```
Enables real LLM guidance with preference learning.

#### VizDoom with LLM Integration
```bash
# Train VizDoom with LLM guidance
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 96 \
    --patch 16 \
    --vit-dim 256 \
    --vit-depth 6 \
    --vit-heads 8 \
    --steps 100000 \
    --batch-size 32 \
    --lr 3e-4 \
    --warmup-steps 2000 \
    --scenario basic \
    --output-dir outputs/vizdoom_vit_experiment \
    --llm-enabled \
    --llm-provider offline_testing \
    --render
```
Enables LLM guidance for VizDoom training with visual rendering.

### LLM Configuration

Add to your config YAML:
```yaml
llm:
  enabled: true
  provider: offline_testing  # or openai, replay
  replanning_interval: 50
  pref_max: 0.3
  temperature: 0.2
  model: gpt-4o-mini        # for OpenAI provider
  max_retries: 3
  replay_dir: llm_replays   # for replay provider
```

### LLM Features

1. **Goal Setting**: LLM proposes primary goals and subgoals at episode start
2. **Plan Sketching**: High-level plan hints bias ~25-50% of MPC candidates  
3. **Preference Learning**: Safe weight adjustments clamped to `pref_max`
4. **Episode Critique**: Constructive feedback on failure modes and improvements

### Safety Features

- **Preference Clamping**: All weight deltas clamped to `[-pref_max, pref_max]`
- **Immutable IC Preservation**: LLM cannot override safety intrinsic costs
- **Conservative Fallbacks**: Safe defaults when LLM fails or validation errors
- **Network-Free Testing**: Offline provider enables CI without API dependencies

---

⭐ **Star this repo** if you find WaveJEPA useful for your research or projects!

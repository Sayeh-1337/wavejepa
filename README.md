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

WaveJEPA supports vision-based training on VizDoom environments:

```bash
# Install VizDoom (required for vision training)
pip install vizdoom

# Train on VizDoom basic scenario with default settings
python -m wavejepa.cli.train_vizdoom --steps 100000

# Train with custom configuration
python -m wavejepa.cli.train_vizdoom \
    --steps 200000 \
    --encoder conv \
    --img-size 96 \
    --stack 4 \
    --horizon 8 \
    --batch-size 64

# Train with ViT encoder 
python -m wavejepa.cli.train_vizdoom \
    --encoder vit \
    --img-size 112 \
    --stack 4

#Train with ViT encoder and custom configuration

python -m wavejepa.cli.train_vizdoom --steps 20000 \
    --encoder vit --img-size 128 --stack 4 \ 
    --vit-dim 256 --vit-depth 6 \
    --vit-heads 6 --patch 16



# Use configuration file
python -m wavejepa.cli.train --config examples/config_vizdoom.yaml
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
    --scenario basic.wad \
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

4- Scenarios Available:
- `basic.wad` (recommended for testing)
- `deadly_corridor.wad`
- `defend_the_center.wad`
- `health_gathering.wad`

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
    --scenario basic.wad \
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

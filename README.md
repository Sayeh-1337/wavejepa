# WaveJEPA: Universal Agent with H-JEPA and Neural Cellular Automata

WaveJEPA is a production-grade implementation of a universal agent that combines:

- **H-JEPA-style latent world modeling** with EMA target encoders and cosine distance loss
- **Neural Cellular Automata (CA)** for latent dynamics over grids 
- **Immutable intrinsic cost functions** for task specification
- **Value critics** for immediate and long-horizon value estimation  
- **HDC (Hyperdimensional Computing)** episodic memory for planning
- **Model Predictive Control (MPC)** with random shooting and optional CEM
- **Modality adapters** supporting VECTOR, VISION, AUDIO, and 1D signals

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

### 3. Value Learning
- **Critic Network**: Predicts discounted value and immediate intrinsic cost
- **TD Learning**: Temporal difference updates with immutable intrinsic cost targets
- **Dual Heads**: Separate outputs for value estimation and cost prediction

### 4. Planning (MPC)
- **Candidate Generation**: Mix of random shooting + HDC memory retrieval
- **Model Rollouts**: Use Neural CA for latent-space trajectory evaluation
- **Action Selection**: Choose first action of highest-value sequence
- **Optional CEM**: Cross-entropy method for iterative refinement

### 5. Memory (HDC)
- **Hypervector Encoding**: Random projection of latent states  
- **Binding & Bundling**: Associate states with actions via HDC operations
- **Episode Storage**: Bundle state-action pairs into episode representations
- **Similarity Retrieval**: Cosine similarity for planning seed candidates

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

# Planning
planner:
  horizon: 10
  num_candidates: 100
  cem_enabled: false
  random_ratio: 0.7
  hdc_ratio: 0.3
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

⭐ **Star this repo** if you find WaveJEPA useful for your research or projects!

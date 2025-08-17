# Contributing to WaveJEPA

Thank you for your interest in contributing to WaveJEPA! This document provides guidelines for contributing to the project.

## 🎯 Development Philosophy

WaveJEPA follows these principles:

- **Clean Architecture**: Clear separation between domain, application, and infrastructure layers
- **SOLID Principles**: Single responsibility, open/closed, Liskov substitution, interface segregation, dependency inversion
- **Type Safety**: 100% type hints with mypy strict mode
- **Test Coverage**: Aim for >80% test coverage
- **Documentation**: Comprehensive docstrings and architectural documentation

## 🛠️ Development Setup

### Prerequisites

- Python 3.10 or higher
- Git
- Conda (recommended) or pip

### Setup Instructions

1. **Fork and Clone**
   ```bash
   git clone https://github.com/YOUR_USERNAME/wavejepa.git
   cd wavejepa
   ```

2. **Create Development Environment**
   ```bash
   # Using conda (recommended)
   conda env create -f environment.yml
   conda activate wavejepa
   
   # Or using pip
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -e ".[dev]"
   ```

3. **Install Pre-commit Hooks**
   ```bash
   pre-commit install
   ```

4. **Verify Setup**
   ```bash
   make check
   ```

## 🔄 Development Workflow

### 1. Create Feature Branch
```bash
git checkout -b feature/your-feature-name
```

### 2. Development Cycle
```bash
# Make changes
# ...

# Format code
make format

# Run linting
make lint

# Type checking
make typecheck

# Run tests
make test

# Full check
make check
```

### 3. Commit Guidelines

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```bash
# Format: <type>(<scope>): <description>

git commit -m "feat(planner): add CEM strategy implementation"
git commit -m "fix(encoder): handle edge case in vector encoding"  
git commit -m "docs(architecture): update planning section"
git commit -m "test(critic): add unit tests for value prediction"
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions/changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `ci`: CI/CD changes

### 4. Pull Request Process

1. **Update Tests**: Add/update tests for your changes
2. **Update Documentation**: Update docstrings, README, etc.
3. **Run Full Test Suite**: `make test`
4. **Create Pull Request**: Use PR template
5. **Address Reviews**: Respond to feedback promptly

## 📝 Code Standards

### Python Style

We use **Black** for formatting and **Ruff** for linting:

```bash
# Auto-format code
black wavejepa tests examples

# Check linting
ruff check wavejepa tests examples

# Fix auto-fixable issues
ruff check --fix wavejepa tests examples
```

### Type Hints

All code must have complete type hints:

```python
from typing import List, Optional, Protocol
import torch

# Good
def encode_observation(obs: torch.Tensor) -> LatentGrid:
    """Encode observation to latent grid.
    
    Args:
        obs: Input observation tensor
        
    Returns:
        Encoded latent grid representation
    """
    # Implementation...

# Bad
def encode_observation(obs):
    # Implementation...
```

### Docstring Style

Use **numpy-style** docstrings:

```python
def plan_action_sequence(
    self,
    initial_state: LatentGrid,
    horizon: int,
    num_candidates: int = 100
) -> ActionSequence:
    """Plan optimal action sequence using MPC.
    
    This method generates candidate action sequences, evaluates them
    using the world model and critic, and returns the best sequence.
    
    Parameters
    ----------
    initial_state : LatentGrid
        Initial latent state for planning
    horizon : int
        Planning horizon (number of actions)
    num_candidates : int, optional
        Number of candidate sequences to evaluate, by default 100
        
    Returns
    -------
    ActionSequence
        Optimal action sequence
        
    Raises
    ------
    ValueError
        If horizon is non-positive
        
    Examples
    --------
    >>> planner = MPCPlanner(world_model, critic, memory, config)
    >>> latent = encoder.encode(observation)
    >>> actions = planner.plan_action_sequence(latent, horizon=10)
    """
```

## 🧪 Testing Guidelines

### Test Structure

```
tests/
├── unit/                 # Unit tests for individual components
│   ├── test_hdc.py      # HDC memory tests
│   ├── test_ca.py       # Neural CA tests  
│   └── test_critic.py   # Critic tests
├── integration/          # Integration tests
│   └── test_agent_cartpole.py
└── fixtures/            # Shared test fixtures
    └── configs.py
```

### Writing Tests

Use **pytest** with descriptive test names:

```python
import pytest
import torch
from wavejepa.domain.hdc import HDCMemory

class TestHDCMemory:
    """Test suite for HDC episodic memory."""
    
    @pytest.fixture
    def hdc_memory(self):
        """Create HDC memory for testing."""
        return HDCMemory(
            latent_dim=64,
            hv_dim=1000, 
            num_actions=4,
            device="cpu",
            seed=42
        )
    
    def test_encode_latent_returns_correct_shape(self, hdc_memory):
        """Test that latent encoding returns correct hypervector shape."""
        latent = torch.randn(8, 8, 8)  # C=8, H=8, W=8
        
        hv = hdc_memory.encode_latent(latent)
        
        assert hv.shape == (1000,)  # hv_dim
        assert hv.dtype == torch.float32
        assert torch.all(torch.abs(hv) == 1.0)  # Bipolar
    
    def test_add_episode_stores_correctly(self, hdc_memory):
        """Test that episodes are stored correctly in memory."""
        latents = [torch.randn(8, 8, 8) for _ in range(5)]
        actions = [0, 1, 0, 1, 0]
        
        initial_size = hdc_memory.size()
        hdc_memory.add_episode(latents, actions)
        
        assert hdc_memory.size() == initial_size + 1
    
    def test_retrieve_returns_valid_sequences(self, hdc_memory):
        """Test that retrieval returns valid action sequences."""
        # Add some episodes first
        for _ in range(3):
            latents = [torch.randn(8, 8, 8) for _ in range(5)]
            actions = [torch.randint(0, 4, ()).item() for _ in range(5)]
            hdc_memory.add_episode(latents, actions)
        
        query_latent = torch.randn(8, 8, 8)
        sequences = hdc_memory.retrieve(query_latent, horizon=5, top_k=2)
        
        assert len(sequences) <= 2
        for seq in sequences:
            assert len(seq) == 5
            assert all(0 <= action < 4 for action in seq)
```

### Integration Tests

Test component interactions:

```python
def test_agent_can_complete_episode(cartpole_config):
    """Integration test: agent completes CartPole episode."""
    # Create all components
    env = create_environment(cartpole_config.environment)
    agent = create_agent(cartpole_config)
    
    # Run episode
    obs, _ = env.reset()
    agent.reset_episode()
    
    total_reward = 0
    for step in range(100):  # Max steps
        action = agent.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            break
    
    stats = agent.end_episode(obs)
    
    # Verify episode completed successfully
    assert stats["steps"] > 0
    assert "total_intrinsic_cost" in stats
    assert total_reward > 0
```

## 🔌 Adding New Components

### 1. New Environment

```python
# 1. Create wrapper in infrastructure/envs/
class MyEnvironment(Environment):
    def __init__(self, config: EnvironmentConfig):
        # Initialize environment
        
    def reset(self, seed: Optional[int] = None) -> Observation:
        # Reset implementation
        
    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Dict]:
        # Step implementation

# 2. Add to factory function
def create_environment(config: EnvironmentConfig) -> Environment:
    if config.name == "MyEnvironment":
        return MyEnvironment(config)
    # ...

# 3. Add tests
class TestMyEnvironment:
    def test_reset_returns_valid_observation(self): ...
    def test_step_returns_valid_transition(self): ...

# 4. Add example config
# examples/config_my_env.yaml
```

### 2. New Encoder

```python
# 1. Implement encoder interface
class MyEncoder(nn.Module, Encoder):
    def __init__(self, perception_config: PerceptionConfig, grid_config: GridConfig):
        # Initialize architecture
        
    def encode(self, observation: Observation) -> LatentGrid:
        # Encoding implementation
        
    @property
    def output_shape(self) -> Tuple[int, int, int]:
        return (self.channels, self.height, self.width)

# 2. Add to factory
def create_encoder(perception_config: PerceptionConfig) -> Encoder:
    if perception_config.encoder_type == "my_encoder":
        return MyEncoder(perception_config)
    # ...

# 3. Add configuration schema
class PerceptionConfig(BaseModel):
    encoder_type: Literal["linear", "conv", "vit", "my_encoder"] = "linear"
    my_encoder_param: int = Field(default=64, description="My encoder parameter")

# 4. Add tests
class TestMyEncoder:
    def test_encode_returns_correct_shape(self): ...
    def test_forward_pass_gradients(self): ...
```

### 3. New Intrinsic Cost

```python
# 1. Inherit from base class
class MyIntrinsicCost(BaseIntrinsicCost):
    def __init__(self, param1: float, param2: float):
        super().__init__()
        self.param1 = param1
        self.param2 = param2
    
    def compute(self, observation: Observation) -> IntrinsicCost:
        # Cost computation from observation
        
    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        # Cost computation from latent

# 2. Register with factory
IntrinsicCostFactory.register("my_cost", MyIntrinsicCost)

# 3. Add configuration
class IntrinsicCostConfig(BaseModel):
    cost_type: Literal["cartpole", "vision", "my_cost"] = "cartpole"
    param1: float = Field(default=1.0, description="Parameter 1")
    param2: float = Field(default=0.5, description="Parameter 2")
```

## 📚 Documentation

### Code Documentation

- **All public classes/methods**: Must have docstrings
- **Complex algorithms**: Add inline comments explaining logic
- **Configuration options**: Document in schema with descriptions
- **Examples**: Include usage examples in docstrings

### Architecture Documentation

When adding significant features:

1. **Update ARCHITECTURE.md**: Add new component descriptions
2. **Update README.md**: Add to feature list and examples
3. **Add examples/**: Create configuration examples
4. **Class diagrams**: Update if class relationships change

### API Documentation

We use **Sphinx** for API documentation:

```bash
# Generate docs (planned)
cd docs/
make html
```

## 🐛 Bug Reports

### Before Reporting

1. **Search existing issues**: Check if bug already reported
2. **Verify on latest version**: Ensure bug exists in main branch
3. **Minimal reproduction**: Create smallest possible example

### Bug Report Template

```markdown
## Bug Description
Clear description of the bug

## Steps to Reproduce
1. Step one
2. Step two  
3. ...

## Expected Behavior
What should happen

## Actual Behavior  
What actually happens

## Environment
- OS: [e.g., Ubuntu 20.04]
- Python version: [e.g., 3.10.5]
- WaveJEPA version: [e.g., 0.1.0]
- Dependencies: [relevant package versions]

## Minimal Code Example
```python
# Minimal code that reproduces the issue
```

## Additional Context
Screenshots, logs, etc.
```

## ✨ Feature Requests

### Feature Request Template

```markdown
## Feature Description
Clear description of the proposed feature

## Motivation
Why is this feature needed? What problem does it solve?

## Proposed API
How would users interact with this feature?

```python
# Example usage
```

## Implementation Notes
Any implementation ideas or constraints

## Alternatives Considered
Other solutions you considered
```

## 🏆 Recognition

Contributors will be:

- **Listed in README**: Contributor section
- **Git History**: Preserved in commit history
- **Release Notes**: Mentioned in version releases
- **Issues/PRs**: Credited in closing issues

## 📞 Getting Help

- **GitHub Discussions**: For questions and ideas
- **GitHub Issues**: For bugs and feature requests  
- **Code Review**: All PRs reviewed by maintainers
- **Discord/Slack**: Community chat (planned)

## 📋 Checklist for Contributors

Before submitting a PR:

- [ ] Code follows style guidelines (black, ruff)
- [ ] Type hints added (mypy clean)
- [ ] Tests added/updated (pytest)
- [ ] Documentation updated (docstrings, README)
- [ ] Example configs updated (if applicable)
- [ ] Changelog updated (if applicable)
- [ ] All checks pass (`make check`)

---

Thank you for contributing to WaveJEPA! 🚀

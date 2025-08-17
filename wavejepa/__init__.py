"""WaveJEPA: Universal agent with H-JEPA latent world modeling and Neural Cellular Automata."""

__version__ = "0.1.0"
__author__ = "WaveJEPA Team"
__email__ = "team@wavejepa.ai"

from wavejepa.application.agent import Agent
from wavejepa.application.training import Trainer

__all__ = ["Agent", "Trainer"]

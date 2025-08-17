"""Training CLI for WaveJEPA."""

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
import rich.logging
from rich.console import Console

from wavejepa.config.loader import load_config
from wavejepa.application.training import Trainer
from wavejepa.application.agent import Agent
from wavejepa.application.configurator import create_configurator
from wavejepa.infrastructure.envs.cartpole import create_environment
from wavejepa.infrastructure.perception.vector_encoder import create_vector_encoder
from wavejepa.infrastructure.worldmodel.neural_ca import NeuralCA
from wavejepa.infrastructure.worldmodel.ensemble_ca import EnsembleCA, create_neural_ca_factory
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.domain.hdc import HDCMemory
from wavejepa.domain.intrinsic_cost import IntrinsicCostFactory


app = typer.Typer(name="wavejepa-train", help="Train WaveJEPA agent")
console = Console()


def setup_logging(level: str = "INFO") -> None:
    """Setup rich logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[rich.logging.RichHandler(console=console, rich_tracebacks=True)]
    )


@app.command()
def main(
    config: str = typer.Option(
        "examples/config_cartpole.yaml",
        "--config", "-c",
        help="Path to configuration file"
    ),
    output_dir: str = typer.Option(
        "outputs",
        "--output-dir", "-o",
        help="Output directory for logs and checkpoints"
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level"
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume", "-r",
        help="Path to checkpoint to resume from"
    ),
) -> None:
    """Train WaveJEPA agent."""
    
    # Setup logging
    setup_logging(log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        console.print(f"[blue]Loading configuration from: {config}")
        wavejepa_config = load_config(config)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create environment
        console.print("[blue]Creating environment...")
        env = create_environment(wavejepa_config.environment, wavejepa_config.training.seed)
        
        # Create encoder
        console.print("[blue]Creating encoder...")
        encoder = create_vector_encoder(
            wavejepa_config.perception,
            wavejepa_config.grid,
            wavejepa_config.training.device
        )
        
        # Create world model
        console.print("[blue]Creating world model...")
        if wavejepa_config.world_model.ensemble > 1:
            # Create ensemble world model
            console.print(f"[green]Using ensemble with {wavejepa_config.world_model.ensemble} models")
            ca_factory = create_neural_ca_factory(
                wavejepa_config.world_model,
                wavejepa_config.grid,
                wavejepa_config.training.device,
                multi_binary=False,
                n_buttons=7
            )
            world_model = EnsembleCA(
                base_factory=ca_factory,
                n_models=wavejepa_config.world_model.ensemble,
                device=wavejepa_config.training.device,
                multi_binary=False,
                n_buttons=7
            )
        else:
            # Create single world model
            world_model = NeuralCA(
                wavejepa_config.world_model,
                wavejepa_config.grid,
                wavejepa_config.training.device
            )
        
        # Create intrinsic cost function
        console.print("[blue]Creating intrinsic cost function...")
        intrinsic_cost = IntrinsicCostFactory.create(
            wavejepa_config.intrinsic_cost.cost_type,
            wavejepa_config.intrinsic_cost.model_dump()
        )
        
        # Create critic
        console.print("[blue]Creating critic...")
        critic = ValueCritic(
            wavejepa_config.critic,
            wavejepa_config.grid,
            wavejepa_config.training.device
        )
        
        # Create HDC memory
        console.print("[blue]Creating HDC memory...")
        latent_dim = (
            wavejepa_config.grid.channels * 
            wavejepa_config.grid.height * 
            wavejepa_config.grid.width
        )
        memory = HDCMemory(
            latent_dim=latent_dim,
            hv_dim=wavejepa_config.hdc.hv_dim,
            num_actions=env.action_space.n,
            device=wavejepa_config.training.device,
            seed=wavejepa_config.training.seed
        )
        
        # Create planner
        console.print("[blue]Creating planner...")
        planner = MPCPlanner(
            world_model=world_model,
            critic=critic,
            memory=memory,
            config=wavejepa_config.planner,
            action_space_size=env.action_space.n,
            device=wavejepa_config.training.device,
            seed=wavejepa_config.training.seed
        )
        
        # Create configurator
        console.print("[blue]Creating configurator...")
        configurator = create_configurator(
            wavejepa_config.configurator,
            "adaptive",
            initial_horizon=wavejepa_config.planner.horizon,
            initial_candidates=wavejepa_config.planner.num_candidates
        )
        
        # Create agent
        console.print("[blue]Creating agent...")
        agent = Agent(
            encoder=encoder,
            world_model=world_model,
            intrinsic_cost=intrinsic_cost,
            critic=critic,
            memory=memory,
            planner=planner,
            configurator=configurator,
            config=wavejepa_config
        )
        
        # Create trainer
        console.print("[blue]Creating trainer...")
        trainer = Trainer(
            agent=agent,
            env=env,
            config=wavejepa_config,
            output_dir=str(output_path)
        )
        
        # Resume from checkpoint if specified
        if resume:
            console.print(f"[blue]Resuming from checkpoint: {resume}")
            trainer.load_checkpoint(resume)
        
        # Start training
        console.print("[green]Starting training...")
        trainer.train()
        
        console.print("[green]Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        console.print(f"[red]Error: {e}")
        sys.exit(1)
    
    finally:
        # Clean up
        if 'env' in locals():
            env.close()


if __name__ == "__main__":
    app()

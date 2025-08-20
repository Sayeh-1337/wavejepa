#!/usr/bin/env python3
"""WaveJEPA 4-Phase Curriculum Training Pipeline."""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.checkpointing import CheckpointManager
from wavejepa.application.orchestration.metrics import MetricsLogger, EvalMetricsAggregator
from wavejepa.application.orchestration.promoter import ModelPromoter, PromotionResult


class CurriculumTrainer:
    """Orchestrates the 4-phase curriculum training pipeline."""
    
    def __init__(
        self,
        base_dir: str,
        run_id: str,
        device: str = "cuda",
        resume_from: Optional[str] = None,
        max_phases: Optional[int] = None,
        skip_eval: bool = True,
        skip_promotion: bool = True,
        start_phase: Optional[str] = None,
    ):
        self.base_dir = Path(base_dir)
        self.run_id = run_id
        self.device = device
        self.resume_from = resume_from
        self.max_phases = max_phases
        self.skip_eval = skip_eval
        self.skip_promotion = skip_promotion
        
        # Setup directories
        self.artifacts_dir = self.base_dir / run_id
        self.config_dir = project_root / "examples"
        self.logs_dir = self.artifacts_dir / "logs"
        
        # Create directories
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Initialize managers
        self.checkpoint_manager = CheckpointManager(str(self.base_dir), run_id)
        self.metrics_logger = MetricsLogger(str(self.base_dir), run_id)
        self.promoter = ModelPromoter(str(self.base_dir))
        
        # Phase configuration
        self.phases = ["A", "B", "C", "D"]
        self.phase_configs = {
            "A": "config_doom_phase_a.yaml",
            "B": "config_doom_phase_b.yaml", 
            "C": "config_doom_phase_c.yaml",
            "D": "config_doom_phase_d.yaml"
        }
        
        # Training state
        self.current_phase = None
        self.phase_results = {}
        self.training_complete = False
        
        # Load resume state if needed
        if resume_from:
            self._load_resume_state(resume_from)
        
        # Allow overriding start phase explicitly
        if start_phase is not None:
            if start_phase not in self.phases:
                raise ValueError(f"Invalid start_phase: {start_phase}")
            self.current_phase = start_phase
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_file = self.logs_dir / f"curriculum_{int(time.time())}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        self.logger = logging.getLogger("CurriculumTrainer")
        self.logger.info(f"Curriculum training started for run: {self.run_id}")
    
    def _load_resume_state(self, resume_path: str):
        """Load training state from resume checkpoint."""
        resume_file = Path(resume_path)
        if not resume_file.exists():
            raise FileNotFoundError(f"Resume file not found: {resume_path}")
        
        with open(resume_file, 'r') as f:
            state = json.load(f)
        
        self.current_phase = state.get("current_phase")
        self.phase_results = state.get("phase_results", {})
        self.training_complete = state.get("training_complete", False)
        
        self.logger.info(f"Resumed from {resume_path}, current phase: {self.current_phase}")
    
    def _save_resume_state(self):
        """Save current training state for resumption."""
        state = {
            "run_id": self.run_id,
            "current_phase": self.current_phase,
            "phase_results": self.phase_results,
            "training_complete": self.training_complete,
            "timestamp": time.time()
        }
        
        resume_file = self.artifacts_dir / "resume_state.json"
        with open(resume_file, 'w') as f:
            json.dump(state, f, indent=2)
        
        self.logger.info(f"Saved resume state to {resume_file}")
    
    def _load_phase_config(self, phase: str) -> Dict[str, Any]:
        """Load configuration for a specific phase."""
        config_file = self.config_dir / self.phase_configs[phase]
        
        if not config_file.exists():
            raise FileNotFoundError(f"Phase config not found: {config_file}")
        
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        self.logger.info(f"Loaded config for phase {phase}: {config_file}")
        return config
    
    def _run_phase_a(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run Phase A: APPO Pixel Policy Bootstrap."""
        self.logger.info("Starting Phase A: APPO Pixel Policy Bootstrap")
        
        # Import here to avoid circular imports
        from wavejepa.cli.train_phase_a_appo import train_phase_a
        
        # Create phase-specific directories
        phase_dir = self.artifacts_dir / "phase_A"
        phase_dir.mkdir(exist_ok=True)
        
        # Run training
        try:
            train_phase_a(
                config_path=str(self.config_dir / self.phase_configs["A"]),
                output_dir=str(phase_dir),
                resume_from=None,
                device=self.device
            )
            
            # Evaluation / Promotion
            if self.skip_eval:
                eval_results = {"skipped": True}
                promotion_result = PromotionResult(
                    passed=True,
                    gate_name="A_to_B",
                    phase="A",
                    metrics={},
                    criteria={},
                    details={"reason": "evaluation_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                ) if self.skip_promotion else PromotionResult(
                    passed=False,
                    gate_name="A_to_B",
                    phase="A",
                    metrics={},
                    criteria={},
                    details={"reason": "promotion_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                )
            else:
                eval_results = self._run_evaluation("A", phase_dir)
                promotion_metrics = eval_results.get("promotion_metrics", {})
                promotion_result = self.promoter.check_promotion_gate("A_to_B", promotion_metrics)
            
            phase_result = {
                "success": True,
                "eval_results": eval_results,
                "promotion_result": promotion_result,
                "checkpoint_dir": str(phase_dir / "checkpoints"),
                "config": config
            }
            
            self.logger.info(f"Phase A completed successfully")
            if promotion_result.promoted:
                self.logger.info(f"Phase A promoted to Phase B")
            else:
                self.logger.warning(f"Phase A failed promotion gate: {promotion_result.reason}")
            
            return phase_result
            
        except Exception as e:
            self.logger.error(f"Phase A failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "config": config
            }
    
    def _run_phase_b(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run Phase B: JEPA/Neural-CA Pretrain."""
        self.logger.info("Starting Phase B: JEPA/Neural-CA Pretrain")
        
        # Import here to avoid circular imports
        from wavejepa.cli.train_phase_b_jepa import train_phase_b
        
        # Create phase-specific directories
        phase_dir = self.artifacts_dir / "phase_B"
        phase_dir.mkdir(exist_ok=True)
        
        # Get checkpoint from Phase A
        phase_a_checkpoint = self.phase_results.get("A", {}).get("checkpoint_dir")
        if not phase_a_checkpoint:
            fallback = self.artifacts_dir / "phase_A" / "phase_a" / "checkpoints"
            if fallback.exists():
                phase_a_checkpoint = str(fallback)
            else:
                raise ValueError("Phase A checkpoint not found")
        
        try:
            train_phase_b(
                config_path=str(self.config_dir / self.phase_configs["B"]),
                output_dir=str(phase_dir),
                phase_a_checkpoint=phase_a_checkpoint,
                resume_from=None,
                device=self.device
            )
            
            # Evaluation / Promotion
            if self.skip_eval:
                eval_results = {"skipped": True}
                promotion_result = PromotionResult(
                    passed=True,
                    gate_name="B_to_C",
                    phase="B",
                    metrics={},
                    criteria={},
                    details={"reason": "evaluation_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                ) if self.skip_promotion else PromotionResult(
                    passed=False,
                    gate_name="B_to_C",
                    phase="B",
                    metrics={},
                    criteria={},
                    details={"reason": "promotion_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                )
            else:
                eval_results = self._run_evaluation("B", phase_dir)
                promotion_metrics = eval_results.get("promotion_metrics", {})
                promotion_result = self.promoter.check_promotion_gate("B_to_C", promotion_metrics)
            
            phase_result = {
                "success": True,
                "eval_results": eval_results,
                "promotion_result": promotion_result,
                "checkpoint_dir": str(phase_dir / "checkpoints"),
                "config": config
            }
            
            self.logger.info(f"Phase B completed successfully")
            if promotion_result.promoted:
                self.logger.info(f"Phase B promoted to Phase C")
            else:
                self.logger.warning(f"Phase B failed promotion gate: {promotion_result.reason}")
            
            return phase_result
            
        except Exception as e:
            self.logger.error(f"Phase B failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "config": config
            }
    
    def _run_phase_c(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run Phase C: Hybrid Joint Training."""
        self.logger.info("Starting Phase C: Hybrid Joint Training")
        
        # Import here to avoid circular imports
        from wavejepa.cli.train_phase_c_hybrid import train_phase_c
        
        # Create phase-specific directories
        phase_dir = self.artifacts_dir / "phase_C"
        phase_dir.mkdir(exist_ok=True)
        
        # Get checkpoints from previous phases
        phase_a_checkpoint = self.phase_results.get("A", {}).get("checkpoint_dir")
        phase_b_checkpoint = self.phase_results.get("B", {}).get("checkpoint_dir")
        
        if not phase_a_checkpoint or not phase_b_checkpoint:
            raise ValueError("Phase A or B checkpoints not found")
        
        try:
            train_phase_c(
                config_path=str(self.config_dir / self.phase_configs["C"]),
                output_dir=str(phase_dir),
                phase_a_checkpoint=phase_a_checkpoint,
                phase_b_checkpoint=phase_b_checkpoint,
                resume_from=None,
                device=self.device
            )
            
            # Evaluation / Promotion
            if self.skip_eval:
                eval_results = {"skipped": True}
                promotion_result = PromotionResult(
                    passed=True,
                    gate_name="C_to_D",
                    phase="C",
                    metrics={},
                    criteria={},
                    details={"reason": "evaluation_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                ) if self.skip_promotion else PromotionResult(
                    passed=False,
                    gate_name="C_to_D",
                    phase="C",
                    metrics={},
                    criteria={},
                    details={"reason": "promotion_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                )
            else:
                eval_results = self._run_evaluation("C", phase_dir)
                promotion_metrics = eval_results.get("promotion_metrics", {})
                promotion_result = self.promoter.check_promotion_gate("C_to_D", promotion_metrics)
            
            phase_result = {
                "success": True,
                "eval_results": eval_results,
                "promotion_result": promotion_result,
                "checkpoint_dir": str(phase_dir / "checkpoints"),
                "config": config
            }
            
            self.logger.info(f"Phase C completed successfully")
            if promotion_result.promoted:
                self.logger.info(f"Phase C promoted to Phase D")
            else:
                self.logger.warning(f"Phase C failed promotion gate: {promotion_result.reason}")
            
            return phase_result
            
        except Exception as e:
            self.logger.error(f"Phase C failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "config": config
            }
    
    def _run_phase_d(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run Phase D: Superintelligence."""
        self.logger.info("Starting Phase D: Superintelligence")
        
        # Import here to avoid circular imports
        from wavejepa.cli.train_phase_d_superintelligence import train_phase_d
        
        # Create phase-specific directories
        phase_dir = self.artifacts_dir / "phase_D"
        phase_dir.mkdir(exist_ok=True)
        
        # Get checkpoints from previous phases
        phase_a_checkpoint = self.phase_results.get("A", {}).get("checkpoint_dir")
        phase_b_checkpoint = self.phase_results.get("B", {}).get("checkpoint_dir")
        phase_c_checkpoint = self.phase_results.get("C", {}).get("checkpoint_dir")
        
        if not all([phase_a_checkpoint, phase_b_checkpoint, phase_c_checkpoint]):
            raise ValueError("Previous phase checkpoints not found")
        
        try:
            train_phase_d(
                config_path=str(self.config_dir / self.phase_configs["D"]),
                output_dir=str(phase_dir),
                phase_a_checkpoint=phase_a_checkpoint,
                phase_b_checkpoint=phase_b_checkpoint,
                phase_c_checkpoint=phase_c_checkpoint,
                resume_from=None,
                device=self.device
            )
            
            # Evaluation / Promotion
            if self.skip_eval:
                eval_results = {"skipped": True}
                promotion_result = PromotionResult(
                    passed=True,
                    gate_name="to_production",
                    phase="D",
                    metrics={},
                    criteria={},
                    details={"reason": "evaluation_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                ) if self.skip_promotion else PromotionResult(
                    passed=False,
                    gate_name="to_production",
                    phase="D",
                    metrics={},
                    criteria={},
                    details={"reason": "promotion_skipped"},
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S")
                )
            else:
                eval_results = self._run_evaluation("D", phase_dir)
                promotion_result = self.promoter.check_promotion_gate("to_production", eval_results)
            
            phase_result = {
                "success": True,
                "eval_results": eval_results,
                "promotion_result": promotion_result,
                "checkpoint_dir": str(phase_dir / "checkpoints"),
                "config": config
            }
            
            self.logger.info(f"Phase D completed successfully")
            if promotion_result.promoted:
                self.logger.info(f"Phase D promoted to production!")
                self.training_complete = True
            else:
                self.logger.warning(f"Phase D failed production gate: {promotion_result.reason}")
            
            return phase_result
            
        except Exception as e:
            self.logger.error(f"Phase D failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "config": config
            }
    
    def _run_evaluation(self, phase: str, phase_dir: Path) -> Dict[str, Any]:
        """Run evaluation for a phase."""
        self.logger.info(f"Running evaluation for phase {phase}")
        
        # Import here to avoid circular imports
        from wavejepa.cli.eval_suite import run_evaluation
        
        # Setup evaluation output
        eval_output_dir = phase_dir / "eval"
        eval_output_dir.mkdir(exist_ok=True)
        
        # Get latest checkpoint
        checkpoint_dir = phase_dir / "checkpoints"
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
        
        # Find latest checkpoint; if none in this phase, fall back to Phase A
        checkpoint_files = list(checkpoint_dir.glob("*.pt"))
        if not checkpoint_files:
            fallback = self.artifacts_dir / "phase_A" / "phase_a" / "checkpoints"
            checkpoint_files = list(fallback.glob("*.pt")) if fallback.exists() else []
            if not checkpoint_files:
                raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir} or fallback {fallback}")
        
        latest_checkpoint = max(checkpoint_files, key=lambda x: x.stat().st_mtime)
        
        try:
            # Run evaluation
            run_evaluation(
                scenarios_config_path=str(self.config_dir / "eval_scenarios.yaml"),
                checkpoint_dir=str(latest_checkpoint.parent),
                output_dir=str(eval_output_dir),
                device=self.device
            )
            
            # Load evaluation results (must be produced by real eval suite)
            eval_results_file = eval_output_dir / "eval_results.json"
            if not eval_results_file.exists():
                raise FileNotFoundError(
                    f"Expected real evaluation results at {eval_results_file}, but file was not found. "
                    "Simulated evaluation is disabled."
                )
            with open(eval_results_file, 'r') as f:
                eval_results = json.load(f)
            
            self.logger.info(f"Evaluation completed for phase {phase}")
            return eval_results
            
        except Exception as e:
            self.logger.error(f"Evaluation failed for phase {phase}: {e}")
            # Do not fall back to simulation
            raise
    
    def _simulate_eval_results(self, phase: str) -> Dict[str, Any]:
        """Simulate evaluation results for testing."""
        # Simulate different performance levels for each phase
        base_metrics = {
            "success_rate": 0.3 + (ord(phase) - ord('A')) * 0.15,  # A: 0.3, B: 0.45, C: 0.6, D: 0.75
            "avg_kills_per_episode": 0.5 + (ord(phase) - ord('A')) * 0.3,
            "avg_deaths_per_episode": 2.0 - (ord(phase) - ord('A')) * 0.3,
            "avg_reward_per_episode": 10.0 + (ord(phase) - ord('A')) * 5.0,
            "stall_percentage": 0.4 - (ord(phase) - ord('A')) * 0.08,
            "avg_episode_time": 120.0 - (ord(phase) - ord('A')) * 10.0
        }
        
        # Create promotion metrics in the expected format
        promotion_metrics = {
            "success_rate": base_metrics["success_rate"],
            "kills_per_episode": base_metrics["avg_kills_per_episode"],
            "time_to_first_kill": 150.0 + (ord(phase) - ord('A')) * 50.0,  # A: 150, B: 200, C: 250, D: 300
            "stall_percentage": base_metrics["stall_percentage"],
            "ammo_efficiency": 3.0 + (ord(phase) - ord('A')) * 0.5,
            "adversarial_gap": 0.1 - (ord(phase) - ord('A')) * 0.02
        }
        
        return {
            "phase": phase,
            "timestamp": time.time(),
            "metrics": base_metrics,
            "promotion_metrics": promotion_metrics,
            "scenario_results": {
                "basic": base_metrics,
                "adversarial": {k: v * 0.7 for k, v in base_metrics.items()}
            }
        }
    
    def _export_final_model(self):
        """Export the final model for production."""
        if not self.training_complete:
            self.logger.warning("Training not complete, skipping export")
            return
        
        self.logger.info("Exporting final model for production")
        
        # Get final checkpoint from Phase D
        phase_d_result = self.phase_results.get("D", {})
        if not phase_d_result.get("success"):
            self.logger.error("Phase D not successful, cannot export")
            return
        
        checkpoint_dir = phase_d_result.get("checkpoint_dir")
        if not checkpoint_dir:
            self.logger.error("Phase D checkpoint not found")
            return
        
        # Import here to avoid circular imports
        from wavejepa.cli.export_inference import export_inference
        
        try:
            export_dir = self.artifacts_dir / "production_export"
            export_dir.mkdir(exist_ok=True)
            
            export_inference(
                checkpoint_dir=checkpoint_dir,
                export_dir=str(export_dir),
                config_path=str(self.config_dir / self.phase_configs["D"]),
                device=self.device
            )
            
            self.logger.info(f"Model exported to {export_dir}")
            
        except Exception as e:
            self.logger.error(f"Export failed: {e}")
    
    def run_curriculum(self) -> Dict[str, Any]:
        """Run the complete curriculum training pipeline."""
        self.logger.info(f"Starting curriculum training pipeline for run: {self.run_id}")
        
        # Determine starting phase
        if self.current_phase is None:
            start_idx = 0
        else:
            start_idx = self.phases.index(self.current_phase)
        
        # Run phases
        for i, phase in enumerate(self.phases[start_idx:], start=start_idx):
            if self.max_phases and i >= self.max_phases:
                self.logger.info(f"Reached max phases limit ({self.max_phases})")
                break
            
            self.current_phase = phase
            self.logger.info(f"Starting phase {phase} ({i+1}/{len(self.phases)})")
            
            # Load phase configuration
            config = self._load_phase_config(phase)
            
            # Run phase
            if phase == "A":
                result = self._run_phase_a(config)
            elif phase == "B":
                result = self._run_phase_b(config)
            elif phase == "C":
                result = self._run_phase_c(config)
            elif phase == "D":
                result = self._run_phase_d(config)
            else:
                raise ValueError(f"Unknown phase: {phase}")
            
            # Store result
            self.phase_results[phase] = result
            
            # Save resume state
            self._save_resume_state()
            
            # Check if phase failed
            if not result.get("success", False):
                self.logger.error(f"Phase {phase} failed, stopping curriculum")
                break
            
            # Check promotion
            promotion_result = result.get("promotion_result")
            if (not self.skip_promotion) and promotion_result and not promotion_result.promoted:
                self.logger.warning(f"Phase {phase} failed promotion gate, stopping curriculum")
                break
            
            # Clear resume flag after successful phase
            self.resume_from = None
        
        # Export final model if training completed
        if self.training_complete:
            self._export_final_model()
        
        # Generate final report
        final_report = self._generate_final_report()
        
        self.logger.info("Curriculum training pipeline completed")
        return final_report
    
    def _generate_final_report(self) -> Dict[str, Any]:
        """Generate final training report."""
        report = {
            "run_id": self.run_id,
            "training_complete": self.training_complete,
            "current_phase": self.current_phase,
            "phase_results": self.phase_results,
            "summary": {
                "total_phases": len(self.phase_results),
                "successful_phases": sum(1 for r in self.phase_results.values() if r.get("success")),
                "promoted_to_production": self.training_complete,
                "final_metrics": None
            },
            "timestamp": time.time()
        }
        
        # Add final metrics if available
        if self.training_complete and "D" in self.phase_results:
            final_eval = self.phase_results["D"].get("eval_results", {})
            report["summary"]["final_metrics"] = final_eval.get("metrics", {})
        
        # Save report
        report_file = self.artifacts_dir / "curriculum_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Final report saved to {report_file}")
        return report


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="WaveJEPA Curriculum Training Pipeline")
    parser.add_argument("--run_id", type=str, required=True, help="Unique run identifier")
    parser.add_argument("--base_dir", type=str, default="artifacts", help="Base artifacts directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--resume_from", type=str, help="Resume from checkpoint file")
    parser.add_argument("--max_phases", type=int, help="Maximum number of phases to run")
    parser.add_argument("--skip_eval", action="store_true", help="Skip evaluation steps (no simulation fallback)")
    parser.add_argument("--skip_promotion", action="store_true", help="Skip promotion gates and continue phases")
    parser.add_argument("--start_phase", type=str, choices=["A", "B", "C", "D"], help="Start from a specific phase")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = CurriculumTrainer(
        base_dir=args.base_dir,
        run_id=args.run_id,
        device=args.device,
        resume_from=args.resume_from,
        max_phases=args.max_phases,
        skip_eval=args.skip_eval,
        skip_promotion=args.skip_promotion,
        start_phase=args.start_phase,
    )
    
    try:
        # Run curriculum
        report = trainer.run_curriculum()
        
        # Print summary
        print(f"\nCurriculum Training Summary:")
        print(f"  Run ID: {report['run_id']}")
        print(f"  Training Complete: {report['training_complete']}")
        print(f"  Final Phase: {report['current_phase']}")
        print(f"  Successful Phases: {report['summary']['successful_phases']}/{report['summary']['total_phases']}")
        print(f"  Promoted to Production: {report['summary']['promoted_to_production']}")
        
        if report['summary']['final_metrics']:
            metrics = report['summary']['final_metrics']
            print(f"  Final Success Rate: {metrics.get('success_rate', 0):.1%}")
            print(f"  Final Avg Kills: {metrics.get('avg_kills_per_episode', 0):.2f}")
        
    except KeyboardInterrupt:
        print("Curriculum training interrupted by user")
        trainer._save_resume_state()
    except Exception as e:
        print(f"Curriculum training error: {e}")
        trainer._save_resume_state()
        raise


if __name__ == "__main__":
    main()

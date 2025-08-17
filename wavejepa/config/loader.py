"""Configuration loading and saving utilities."""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from pydantic import ValidationError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from wavejepa.config.schemas import WaveJEPAConfig


def load_yaml(file_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file.
    
    Args:
        file_path: Path to YAML file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        yaml.YAMLError: If YAML parsing fails
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_toml(file_path: Path) -> Dict[str, Any]:
    """Load TOML configuration file.
    
    Args:
        file_path: Path to TOML file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        tomllib.TOMLDecodeError: If TOML parsing fails
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    with open(file_path, "rb") as f:
        return tomllib.load(f)


def load_json(file_path: Path) -> Dict[str, Any]:
    """Load JSON configuration file.
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON parsing fails
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two configuration dictionaries.
    
    Args:
        base: Base configuration dictionary
        override: Override configuration dictionary
        
    Returns:
        Merged configuration dictionary
    """
    merged = base.copy()
    
    for key, value in override.items():
        if (
            key in merged 
            and isinstance(merged[key], dict) 
            and isinstance(value, dict)
        ):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    cli_args: Optional[Dict[str, Any]] = None,
) -> WaveJEPAConfig:
    """Load and validate WaveJEPA configuration.
    
    Args:
        config_path: Path to configuration file (YAML, TOML, or JSON)
        overrides: Dictionary of configuration overrides
        cli_args: Command-line argument overrides
        
    Returns:
        Validated WaveJEPA configuration
        
    Raises:
        ValueError: If configuration is invalid
        FileNotFoundError: If config file doesn't exist
    """
    # Start with default configuration
    config_dict: Dict[str, Any] = {}
    
    # Load from file if provided
    if config_path is not None:
        file_path = Path(config_path)
        
        if file_path.suffix.lower() in [".yaml", ".yml"]:
            file_config = load_yaml(file_path)
        elif file_path.suffix.lower() == ".toml":
            file_config = load_toml(file_path)
        elif file_path.suffix.lower() == ".json":
            file_config = load_json(file_path)
        else:
            raise ValueError(
                f"Unsupported config file format: {file_path.suffix}. "
                "Supported formats: .yaml, .yml, .toml, .json"
            )
        
        config_dict = merge_configs(config_dict, file_config)
    
    # Apply override dictionary if provided
    if overrides:
        config_dict = merge_configs(config_dict, overrides)
    
    # Apply CLI arguments if provided
    if cli_args:
        config_dict = merge_configs(config_dict, cli_args)
    
    # Validate and create config object
    try:
        return WaveJEPAConfig(**config_dict)
    except ValidationError as e:
        raise ValueError(f"Configuration validation failed: {e}") from e


def save_config(
    config: WaveJEPAConfig,
    output_path: Union[str, Path],
    format: str = "yaml"
) -> None:
    """Save configuration to file.
    
    Args:
        config: WaveJEPA configuration to save
        output_path: Output file path
        format: Output format ("yaml", "json", or "toml")
        
    Raises:
        ValueError: If format is not supported
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    config_dict = config.model_dump()
    
    if format.lower() == "yaml":
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(
                config_dict, 
                f, 
                default_flow_style=False, 
                sort_keys=True,
                indent=2
            )
    elif format.lower() == "json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, sort_keys=True)
    elif format.lower() == "toml":
        try:
            import tomli_w
            with open(output_path, "wb") as f:
                tomli_w.dump(config_dict, f)
        except ImportError:
            raise ValueError(
                "tomli_w is required for TOML output. "
                "Install with: pip install tomli_w"
            )
    else:
        raise ValueError(f"Unsupported format: {format}")


def get_config_from_env() -> Dict[str, Any]:
    """Load configuration overrides from environment variables.
    
    Environment variables should be prefixed with WAVEJEPA_ and use
    double underscores to separate nested keys. For example:
    - WAVEJEPA_TRAINING__LEARNING_RATE=0.001
    - WAVEJEPA_GRID__CHANNELS=64
    
    Returns:
        Dictionary of configuration overrides
    """
    config_overrides: Dict[str, Any] = {}
    
    for key, value in os.environ.items():
        if not key.startswith("WAVEJEPA_"):
            continue
        
        # Remove prefix and convert to lowercase
        config_key = key[9:].lower()  # Remove "WAVEJEPA_"
        
        # Split nested keys
        key_parts = config_key.split("__")
        
        # Navigate/create nested dictionary structure
        current_dict = config_overrides
        for part in key_parts[:-1]:
            if part not in current_dict:
                current_dict[part] = {}
            current_dict = current_dict[part]
        
        # Set the final value with type conversion
        final_key = key_parts[-1]
        current_dict[final_key] = _convert_env_value(value)
    
    return config_overrides


def _convert_env_value(value: str) -> Union[str, int, float, bool]:
    """Convert environment variable string to appropriate type.
    
    Args:
        value: String value from environment variable
        
    Returns:
        Converted value with appropriate type
    """
    # Try boolean conversion
    if value.lower() in ("true", "yes", "1", "on"):
        return True
    elif value.lower() in ("false", "no", "0", "off"):
        return False
    
    # Try integer conversion
    try:
        if "." not in value:
            return int(value)
    except ValueError:
        pass
    
    # Try float conversion
    try:
        return float(value)
    except ValueError:
        pass
    
    # Return as string
    return value


def create_config_template(output_path: Union[str, Path]) -> None:
    """Create a template configuration file with default values.
    
    Args:
        output_path: Path where template will be saved
    """
    default_config = WaveJEPAConfig()
    save_config(default_config, output_path, format="yaml")


def validate_config_file(config_path: Union[str, Path]) -> bool:
    """Validate a configuration file without loading it.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        True if configuration is valid, False otherwise
    """
    try:
        load_config(config_path)
        return True
    except (ValueError, FileNotFoundError, ValidationError):
        return False

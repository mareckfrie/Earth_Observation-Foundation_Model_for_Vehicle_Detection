"""Configuration management for the Space_DP project.

Provides utilities to load, validate, and resolve paths from YAML
configuration files into Python dictionaries with absolute paths.
"""

from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.
    
    Returns:
        Path: Absolute path of the repository root.
    """
    return Path(__file__).resolve().parent.parent


def resolve_paths(config: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """Recursively resolve relative paths defined in the configuration.
    
    Args:
        config: Raw configuration dictionary parsed from YAML.
        root: Absolute root directory used as the reference.

    Returns:
        Dict[str, Any]: Configuration dictionary with resolved paths.
    """
    if "paths" in config:
        paths = config["paths"]
        for key, val in paths.items():
            if isinstance(val, str) and not val.startswith(("/", "\\")):
                paths[key] = str((root / val).resolve())
    return config


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML file. Defaults to 'config/config.yaml'.

    Returns:
        Dict[str, Any]: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the specified config file does not exist.
    """
    root = get_project_root()
    if config_path is None:
        path = root / "config" / "config.yaml"
    else:
        path = Path(config_path)
        if not path.is_absolute():
            path = (root / path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["_project_root"] = str(root)
    config["_config_path"] = str(path)
    config = resolve_paths(config, root)

    return config

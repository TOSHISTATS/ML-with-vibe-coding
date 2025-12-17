"""Utility functions for the PD model project."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def get_timestamp() -> str:
    """
    Get current timestamp in YYYYMMDD_HHMMSS format.

    Returns:
        str: Formatted timestamp string.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary to JSON file with automatic directory creation.

    Args:
        data: Dictionary to save.
        filepath: Path to output JSON file.
    """
    file_path = Path(filepath)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load JSON file.

    Args:
        filepath: Path to JSON file.

    Returns:
        Dict: Loaded data.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    return data

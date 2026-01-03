"""I/O utilities for loading detection data from various formats."""

import io
import json
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from src.models.detection import Detection


def load_detections_from_json(file_path: str | Path | BinaryIO) -> list[Detection]:
    """Load detections from a JSON file.

    Expected JSON format:
    {
        "detections": [
            {
                "x_center": float,
                "y_center": float,
                "width": float,
                "height": float,
                "confidence": float
            },
            ...
        ]
    }

    Or as a list directly:
    [
        {
            "x_center": float,
            "y_center": float,
            "width": float,
            "height": float,
            "confidence": float
        },
        ...
    ]

    Args:
        file_path: Path to the JSON file or a file-like object (BytesIO)

    Returns:
        List of Detection objects

    Raises:
        FileNotFoundError: If the file doesn't exist (only for file paths)
        ValueError: If the JSON format is invalid
    """
    # Handle file-like objects (BytesIO)
    if isinstance(file_path, (io.BytesIO, io.BufferedReader)):
        data: dict[str, Any] | list[dict[str, Any]] = json.load(file_path)
    else:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {file_path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

    # Handle both formats: {"detections": [...]} or [...]
    if isinstance(data, dict):
        if "detections" in data:
            detections_data = data["detections"]
        else:
            raise ValueError("JSON must contain 'detections' key or be a list directly")
    elif isinstance(data, list):
        detections_data = data
    else:
        raise ValueError("JSON must be a dict with 'detections' key or a list")

    detections: list[Detection] = []
    for item in detections_data:
        try:
            detections.append(Detection.from_dict(item))
        except KeyError as e:
            raise ValueError(f"Missing required field in detection: {e}") from e

    return detections


def load_detections_from_csv(file_path: str | Path | BinaryIO) -> list[Detection]:
    """Load detections from a CSV file.

    Expected CSV format with headers:
    x_center,y_center,width,height,confidence

    Args:
        file_path: Path to the CSV file or a file-like object (BytesIO)

    Returns:
        List of Detection objects

    Raises:
        FileNotFoundError: If the file doesn't exist (only for file paths)
        ValueError: If the CSV format is invalid
    """
    # Handle file-like objects (BytesIO)
    if isinstance(file_path, (io.BytesIO, io.BufferedReader)):
        df = pd.read_csv(file_path)
    else:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")

        df = pd.read_csv(path)

    required_columns = ["x_center", "y_center", "width", "height", "confidence"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV missing required columns: {missing_columns}")

    detections: list[Detection] = []
    for _, row in df.iterrows():
        try:
            detections.append(
                Detection(
                    x_center=float(row["x_center"]),
                    y_center=float(row["y_center"]),
                    width=float(row["width"]),
                    height=float(row["height"]),
                    confidence=float(row["confidence"]),
                )
            )
        except (ValueError, KeyError) as e:
            raise ValueError(f"Invalid row in CSV: {e}") from e

    return detections


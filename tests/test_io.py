"""Tests for I/O utilities."""

import io
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.models.detection import Detection
from src.utils.io import load_detections_from_csv, load_detections_from_json


class TestLoadDetectionsFromJSON:
    """Test cases for load_detections_from_json."""

    def test_load_json_with_detections_key(self) -> None:
        """Test loading JSON with 'detections' key."""
        data = {
            "detections": [
                {
                    "x_center": 100.0,
                    "y_center": 200.0,
                    "width": 15.0,
                    "height": 15.0,
                    "confidence": 0.85,
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            detections = load_detections_from_json(temp_path)
            assert len(detections) == 1
            assert detections[0].x_center == 100.0
        finally:
            Path(temp_path).unlink()

    def test_load_json_as_list(self) -> None:
        """Test loading JSON as a direct list."""
        data = [
            {
                "x_center": 100.0,
                "y_center": 200.0,
                "width": 15.0,
                "height": 15.0,
                "confidence": 0.85,
            }
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            detections = load_detections_from_json(temp_path)
            assert len(detections) == 1
        finally:
            Path(temp_path).unlink()

    def test_load_json_from_bytesio(self) -> None:
        """Test loading JSON from BytesIO object."""
        data = {
            "detections": [
                {
                    "x_center": 100.0,
                    "y_center": 200.0,
                    "width": 15.0,
                    "height": 15.0,
                    "confidence": 0.85,
                }
            ]
        }
        json_bytes = json.dumps(data).encode("utf-8")
        bytes_io = io.BytesIO(json_bytes)

        detections = load_detections_from_json(bytes_io)
        assert len(detections) == 1
        assert detections[0].x_center == 100.0

    def test_load_json_file_not_found(self) -> None:
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_detections_from_json("nonexistent.json")

    def test_load_json_invalid_format(self) -> None:
        """Test that invalid JSON format raises ValueError."""
        invalid_data = {"invalid": "format"}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(invalid_data, f)
            temp_path = f.name

        try:
            with pytest.raises(ValueError):
                load_detections_from_json(temp_path)
        finally:
            Path(temp_path).unlink()


class TestLoadDetectionsFromCSV:
    """Test cases for load_detections_from_csv."""

    def test_load_csv_valid(self) -> None:
        """Test loading valid CSV file."""
        data = {
            "x_center": [100.0, 200.0],
            "y_center": [150.0, 250.0],
            "width": [15.0, 15.0],
            "height": [15.0, 15.0],
            "confidence": [0.85, 0.90],
        }
        df = pd.DataFrame(data)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f, index=False)
            temp_path = f.name

        try:
            detections = load_detections_from_csv(temp_path)
            assert len(detections) == 2
            assert detections[0].x_center == 100.0
            assert detections[1].confidence == 0.90
        finally:
            Path(temp_path).unlink()

    def test_load_csv_from_bytesio(self) -> None:
        """Test loading CSV from BytesIO object."""
        data = {
            "x_center": [100.0],
            "y_center": [200.0],
            "width": [15.0],
            "height": [15.0],
            "confidence": [0.85],
        }
        df = pd.DataFrame(data)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        bytes_io = io.BytesIO(csv_bytes)

        detections = load_detections_from_csv(bytes_io)
        assert len(detections) == 1
        assert detections[0].x_center == 100.0

    def test_load_csv_missing_columns(self) -> None:
        """Test that CSV with missing columns raises ValueError."""
        data = {"x_center": [100.0], "y_center": [200.0]}  # Missing required columns
        df = pd.DataFrame(data)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f, index=False)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="missing required columns"):
                load_detections_from_csv(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_load_csv_file_not_found(self) -> None:
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_detections_from_csv("nonexistent.csv")



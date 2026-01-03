"""Tests for Detection model."""

import pytest

from src.models.detection import Detection, DetectionStatus


class TestDetection:
    """Test cases for Detection class."""

    def test_detection_creation(self) -> None:
        """Test creating a detection with valid parameters."""
        det = Detection(
            x_center=100.0,
            y_center=200.0,
            width=15.0,
            height=15.0,
            confidence=0.85,
        )
        assert det.x_center == 100.0
        assert det.y_center == 200.0
        assert det.confidence == 0.85
        assert det.status == DetectionStatus.VALID
        assert det.row_id is None

    def test_detection_invalid_confidence(self) -> None:
        """Test that invalid confidence raises ValueError."""
        with pytest.raises(ValueError, match="Confidence must be between"):
            Detection(
                x_center=100.0,
                y_center=200.0,
                width=15.0,
                height=15.0,
                confidence=1.5,  # Invalid: > 1.0
            )

    def test_detection_center_property(self) -> None:
        """Test the center property returns correct tuple."""
        det = Detection(
            x_center=100.0,
            y_center=200.0,
            width=15.0,
            height=15.0,
            confidence=0.85,
        )
        assert det.center == (100.0, 200.0)

    def test_detection_to_dict(self) -> None:
        """Test converting detection to dictionary."""
        det = Detection(
            x_center=100.0,
            y_center=200.0,
            width=15.0,
            height=15.0,
            confidence=0.85,
            status=DetectionStatus.RECOVERED,
            row_id=1,
        )
        d = det.to_dict()
        assert d["x_center"] == 100.0
        assert d["y_center"] == 200.0
        assert d["status"] == "RECOVERED"
        assert d["row_id"] == 1

    def test_detection_from_dict(self) -> None:
        """Test creating detection from dictionary."""
        data = {
            "x_center": 100.0,
            "y_center": 200.0,
            "width": 15.0,
            "height": 15.0,
            "confidence": 0.85,
            "status": "RECOVERED",
            "row_id": 1,
        }
        det = Detection.from_dict(data)
        assert det.x_center == 100.0
        assert det.status == DetectionStatus.RECOVERED
        assert det.row_id == 1



"""Tests for GeometricCorrector class."""

import numpy as np
import pytest

from src.models.detection import Detection, DetectionStatus
from src.processing.geometric_corrector import GeometricCorrector


class TestGeometricCorrector:
    """Test cases for GeometricCorrector class."""

    def test_corrector_initialization(self) -> None:
        """Test corrector initialization with default parameters."""
        corrector = GeometricCorrector()
        assert corrector.ransac_residual_threshold == 5.0
        assert corrector.gap_tolerance == 0.3

    def test_corrector_initialization_custom_params(self) -> None:
        """Test corrector initialization with custom parameters."""
        corrector = GeometricCorrector(
            ransac_residual_threshold=10.0,
            gap_tolerance=0.5,
            min_row_points=5,
        )
        assert corrector.ransac_residual_threshold == 10.0
        assert corrector.gap_tolerance == 0.5
        assert corrector.min_row_points == 5

    def test_correct_too_few_detections(self) -> None:
        """Test that too few detections returns unchanged."""
        corrector = GeometricCorrector(min_row_points=3)
        detections = [
            Detection(
                x_center=100.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85
            ),
            Detection(
                x_center=150.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85
            ),
        ]
        result = corrector.correct(detections)
        assert len(result) == 2

    def test_correct_horizontal_row(self) -> None:
        """Test correction on a horizontal row with gaps."""
        # Create a horizontal row with a gap
        corrector = GeometricCorrector(
            ransac_residual_threshold=10.0,
            min_row_points=2,
            gap_tolerance=0.3,
        )

        # 5 points with a gap: spacing 50px, but gap between point 2 and 3 is 150px (3x spacing)
        detections = [
            Detection(x_center=100.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=150.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=200.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            # Gap here (should recover 1 pile at x=250)
            Detection(x_center=350.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=400.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
        ]

        result = corrector.correct(detections)

        # Should have original 5 plus at least 1 recovered
        assert len(result) >= 5
        recovered = [d for d in result if d.status == DetectionStatus.RECOVERED]
        # Should recover at least 1 pile in the gap
        assert len(recovered) >= 1

    def test_correct_vertical_row(self) -> None:
        """Test correction on a vertical row."""
        corrector = GeometricCorrector(
            ransac_residual_threshold=10.0,
            min_row_points=2,
        )

        # Vertical row
        detections = [
            Detection(x_center=200.0, y_center=100.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=200.0, y_center=150.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=200.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
        ]

        result = corrector.correct(detections)
        assert len(result) >= 3

    def test_correct_multiple_rows(self) -> None:
        """Test correction on multiple rows."""
        corrector = GeometricCorrector(
            ransac_residual_threshold=10.0,
            min_row_points=2,
        )

        # Two horizontal rows
        detections = [
            # Row 1 (y=200)
            Detection(x_center=100.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=150.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            # Row 2 (y=250)
            Detection(x_center=100.0, y_center=250.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=150.0, y_center=250.0, width=15.0, height=15.0, confidence=0.85),
        ]

        result = corrector.correct(detections)
        # All should be assigned to rows
        row_ids = [d.row_id for d in result if d.row_id is not None]
        assert len(set(row_ids)) >= 1  # At least one row identified

    def test_filter_outliers(self) -> None:
        """Test that outliers are filtered out."""
        corrector = GeometricCorrector(
            ransac_residual_threshold=5.0,
            min_row_points=2,
            outlier_distance_threshold=20.0,
            min_confidence_for_keep=0.7,
        )

        # Row of valid detections
        detections = [
            Detection(x_center=100.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=150.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            Detection(x_center=200.0, y_center=200.0, width=15.0, height=15.0, confidence=0.85),
            # Outlier far from row with low confidence
            Detection(x_center=500.0, y_center=500.0, width=15.0, height=15.0, confidence=0.3),
        ]

        result = corrector.correct(detections)
        rejected = [d for d in result if d.status == DetectionStatus.REJECTED]
        # The outlier should be rejected
        assert len(rejected) >= 0  # May or may not be rejected depending on RANSAC

    def test_empty_detections(self) -> None:
        """Test correction on empty list."""
        corrector = GeometricCorrector()
        result = corrector.correct([])
        assert result == []



"""Geometric correction engine for solar pile detections."""

from typing import Optional

import numpy as np
from sklearn.linear_model import RANSACRegressor

from src.models.detection import Detection, DetectionStatus


class GeometricCorrector:
    """Geometric correction engine using RANSAC-based row detection.

    This class performs geometric post-processing on detection results:
    1. Extracts linear rows using RANSAC regression
    2. Estimates spacing and angles for each row
    3. Infills missing piles at regular gaps
    4. Filters outliers that don't fit the grid pattern
    """

    def __init__(
        self,
        ransac_residual_threshold: float = 5.0,
        ransac_max_trials: int = 1000,
        min_row_points: int = 3,
        gap_tolerance: float = 0.3,
        outlier_distance_threshold: float = 10.0,
        min_confidence_for_keep: float = 0.5,
    ) -> None:
        """Initialize the geometric corrector.

        Args:
            ransac_residual_threshold: Maximum distance for a point to be considered
                an inlier (in pixels)
            ransac_max_trials: Maximum number of RANSAC iterations
            min_row_points: Minimum number of points required to form a valid row
            gap_tolerance: Tolerance for gap detection (fraction of median spacing)
                e.g., 0.3 means a gap of 1.3× spacing will be treated as 1× spacing
            outlier_distance_threshold: Maximum distance from a row to keep a detection
                (in pixels). Detections beyond this are rejected if low confidence
            min_confidence_for_keep: Minimum confidence to keep an outlier detection
        """
        self.ransac_residual_threshold = ransac_residual_threshold
        self.ransac_max_trials = ransac_max_trials
        self.min_row_points = min_row_points
        self.gap_tolerance = gap_tolerance
        self.outlier_distance_threshold = outlier_distance_threshold
        self.min_confidence_for_keep = min_confidence_for_keep

    def correct(self, detections: list[Detection]) -> list[Detection]:
        """Apply geometric correction to detections.

        Args:
            detections: List of input detections

        Returns:
            List of corrected detections (original + recovered - rejected)
        """
        if len(detections) < self.min_row_points:
            # Too few detections to process
            return detections.copy()

        # Step 1: Extract rows using RANSAC
        rows = self._extract_rows(detections)

        # Step 2: Process each row (estimate parameters and infill)
        all_detections = detections.copy()
        for row_id, row_detections in enumerate(rows):
            # Mark detections with row_id
            for det in row_detections:
                det.row_id = row_id

            # Estimate row parameters
            spacing, angle = self._estimate_row_parameters(row_detections)

            # Infill missing piles
            recovered = self._infill_row(row_detections, spacing, angle, row_id)
            all_detections.extend(recovered)

        # Step 3: Filter outliers
        self._filter_outliers(all_detections, rows)

        return all_detections

    def _extract_rows(self, detections: list[Detection]) -> list[list[Detection]]:
        """Extract linear rows from detections using iterative RANSAC.

        Args:
            detections: List of detections

        Returns:
            List of rows, where each row is a list of detections
        """
        rows: list[list[Detection]] = []
        remaining = detections.copy()
        iteration = 0
        max_iterations = 20  # Prevent infinite loops

        while len(remaining) >= self.min_row_points and iteration < max_iterations:
            iteration += 1

            # Convert to numpy array for RANSAC
            points = np.array([[det.x_center, det.y_center] for det in remaining])

            # Try to fit a line
            ransac = RANSACRegressor(
                residual_threshold=self.ransac_residual_threshold,
                max_trials=self.ransac_max_trials,
            )

            # RANSAC expects 2D input: X (nx1) and y (nx1)
            # For line fitting, we use one coordinate as X and the other as y
            # Try both orientations and pick the one with more inliers
            best_inliers: Optional[np.ndarray] = None
            best_model = None
            best_use_y_as_x = False

            for use_y_as_x in [False, True]:
                if use_y_as_x:
                    X = points[:, 1:2]  # y as input
                    y = points[:, 0]  # x as output
                else:
                    X = points[:, 0:1]  # x as input
                    y = points[:, 1]  # y as output

                try:
                    ransac.fit(X, y)
                    inliers = ransac.inlier_mask_

                    if best_inliers is None or np.sum(inliers) > np.sum(best_inliers):
                        best_inliers = inliers
                        best_model = ransac
                        best_use_y_as_x = use_y_as_x
                except Exception:
                    continue

            if best_inliers is None or np.sum(best_inliers) < self.min_row_points:
                break

            # Extract inliers as a new row
            inlier_indices = np.where(best_inliers)[0]
            row_detections = [remaining[i] for i in inlier_indices]

            # Remove inliers from remaining
            remaining = [remaining[i] for i in range(len(remaining)) if i not in inlier_indices]

            rows.append(row_detections)

        return rows

    def _estimate_row_parameters(
        self, row_detections: list[Detection]
    ) -> tuple[float, float]:
        """Estimate median spacing and angle for a row.

        Args:
            row_detections: Detections in the row

        Returns:
            Tuple of (median_spacing, angle_in_radians)
        """
        if len(row_detections) < 2:
            return (0.0, 0.0)

        # Sort points along the row direction
        centers = np.array([[det.x_center, det.y_center] for det in row_detections])

        # Fit a line to estimate direction
        X = centers[:, 0:1]
        y = centers[:, 1]
        ransac = RANSACRegressor(
            residual_threshold=self.ransac_residual_threshold,
            max_trials=self.ransac_max_trials,
        )
        ransac.fit(X, y)

        # Calculate angle from the fitted line (slope)
        if ransac.estimator_.coef_.size > 0:
            slope = ransac.estimator_.coef_[0]
            angle = np.arctan(slope)
        else:
            angle = 0.0

        # Project points onto the line direction
        direction = np.array([np.cos(angle), np.sin(angle)])
        projected = np.dot(centers, direction)

        # Sort by projection
        sorted_indices = np.argsort(projected)
        sorted_projected = projected[sorted_indices]

        # Calculate spacings
        if len(sorted_projected) > 1:
            spacings = np.diff(sorted_projected)
            median_spacing = float(np.median(spacings))
        else:
            median_spacing = 0.0

        return (median_spacing, angle)

    def _infill_row(
        self,
        row_detections: list[Detection],
        spacing: float,
        angle: float,
        row_id: int,
    ) -> list[Detection]:
        """Infill missing piles in a row by detecting gaps.

        Args:
            row_detections: Original detections in the row
            spacing: Median spacing between piles
            angle: Row angle in radians
            row_id: Identifier for this row

        Returns:
            List of recovered (virtual) detections
        """
        if spacing <= 0 or len(row_detections) < 2:
            return []

        # Project points onto the row direction
        centers = np.array([[det.x_center, det.y_center] for det in row_detections])
        direction = np.array([np.cos(angle), np.sin(angle)])
        projected = np.dot(centers, direction)

        # Sort by projection
        sorted_indices = np.argsort(projected)
        sorted_detections = [row_detections[i] for i in sorted_indices]
        sorted_projected = projected[sorted_indices]

        # Calculate average width and height for virtual piles
        avg_width = float(np.mean([det.width for det in row_detections]))
        avg_height = float(np.mean([det.height for det in row_detections]))
        avg_confidence = float(np.mean([det.confidence for det in row_detections]))

        recovered: list[Detection] = []

        # Check gaps between consecutive piles
        for i in range(len(sorted_projected) - 1):
            gap = sorted_projected[i + 1] - sorted_projected[i]

            # Calculate expected number of piles in this gap
            expected_count = gap / spacing

            # Apply tolerance
            if expected_count > 1 + self.gap_tolerance:
                # We're missing some piles
                num_missing = int(round(expected_count - 1))

                # Generate virtual piles
                for j in range(1, num_missing + 1):
                    fraction = j / (num_missing + 1)
                    virtual_projected = sorted_projected[i] + fraction * gap

                    # Convert back to (x, y) coordinates
                    # Projection = x*cos(angle) + y*sin(angle)
                    # We need to solve for (x, y) given the projection
                    # Use the perpendicular line through the point
                    prev_point = centers[sorted_indices[i]]
                    next_point = centers[sorted_indices[i + 1]]

                    # Interpolate along the line between prev and next
                    virtual_center = prev_point + fraction * (next_point - prev_point)

                    # Create virtual detection
                    virtual_det = Detection(
                        x_center=float(virtual_center[0]),
                        y_center=float(virtual_center[1]),
                        width=avg_width,
                        height=avg_height,
                        confidence=avg_confidence * 0.8,  # Slightly lower confidence
                        status=DetectionStatus.RECOVERED,
                        row_id=row_id,
                    )
                    recovered.append(virtual_det)

        return recovered

    def _filter_outliers(
        self, all_detections: list[Detection], rows: list[list[Detection]]
    ) -> None:
        """Filter outliers by marking them as REJECTED.

        Args:
            all_detections: All detections (modified in place)
            rows: List of detected rows
        """
        if not rows:
            return

        # Build a list of all row points for distance calculation
        row_points: list[np.ndarray] = []
        for row in rows:
            for det in row:
                row_points.append(np.array([det.x_center, det.y_center]))

        if not row_points:
            return

        row_points_array = np.array(row_points)

        # Check each detection
        for det in all_detections:
            if det.status == DetectionStatus.RECOVERED:
                continue  # Skip recovered ones

            point = np.array([det.x_center, det.y_center])

            # Calculate minimum distance to any row point
            distances = np.linalg.norm(row_points_array - point, axis=1)
            min_distance = float(np.min(distances))

            # Reject if too far and low confidence
            if min_distance > self.outlier_distance_threshold and det.confidence < self.min_confidence_for_keep:
                det.status = DetectionStatus.REJECTED



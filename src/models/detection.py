"""Detection data structure for solar pile detections."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DetectionStatus(str, Enum):
    """Status of a detection after geometric correction."""

    VALID = "VALID"  # Original validated detection
    RECOVERED = "RECOVERED"  # Geometrically recovered (virtual pile)
    REJECTED = "REJECTED"  # Rejected as outlier/noise


@dataclass
class Detection:
    """Represents a detected solar pile with its geometric properties.

    Attributes:
        x_center: X coordinate of the bounding box center
        y_center: Y coordinate of the bounding box center
        width: Width of the bounding box
        height: Height of the bounding box
        confidence: Detection confidence score (0.0 to 1.0)
        status: Status after geometric correction (default: VALID)
        row_id: Optional row identifier if assigned to a detected row
    """

    x_center: float
    y_center: float
    width: float
    height: float
    confidence: float
    status: DetectionStatus = DetectionStatus.VALID
    row_id: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate detection attributes."""
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")

    @property
    def center(self) -> tuple[float, float]:
        """Get the center point as a tuple."""
        return (self.x_center, self.y_center)

    def to_dict(self) -> dict:
        """Convert detection to dictionary format."""
        return {
            "x_center": self.x_center,
            "y_center": self.y_center,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
            "status": self.status.value,
            "row_id": self.row_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Detection":
        """Create Detection from dictionary."""
        status = DetectionStatus(data.get("status", DetectionStatus.VALID.value))
        return cls(
            x_center=data["x_center"],
            y_center=data["y_center"],
            width=data["width"],
            height=data["height"],
            confidence=data["confidence"],
            status=status,
            row_id=data.get("row_id"),
        )



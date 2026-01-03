# AGENTS.md

AGENTS.md is a simple, open format for guiding coding agents working on this project.

## Project Overview

**Solar Pile Counting & Construction Monitoring System**

A Python application that performs geometric post-processing on raw YOLO+SAHI detection results from drone orthophotos to correct false negatives (missed piles) and false positives (rocks mistaken for piles) using the knowledge that solar piles are installed in strict, regular linear grids.

## Development Environment

- **Language**: Python 3.8+
- **Key Dependencies**: 
  - scikit-learn (RANSAC regression)
  - numpy (geometry processing)
  - Streamlit (UI)
  - Pillow/PIL (image handling)
  - pandas (optional, for CSV handling)
- **Package Management**: uv (via https://github.com/astral-sh/uv)
- **Code Style**: Ruff
- **Testing**: pytest

## Project Structure

```
SolarGeoFix/
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── detection.py          # Detection class/dataclass
│   ├── processing/
│   │   ├── __init__.py
│   │   └── geometric_corrector.py # GeometricCorrector class
│   └── utils/
│       ├── __init__.py
│       └── io.py                  # JSON/CSV file reading utilities
├── app.py                         # Streamlit UI application
├── tests/
│   ├── __init__.py
│   ├── test_detection.py
│   ├── test_geometric_corrector.py
│   └── test_io.py
├── pyproject.toml                 # uv project configuration
├── README.md
└── AGENTS.md
```

## Development Principles

- **Modularity**: Keep data structures, processing logic, and UI completely decoupled
- **Future-Proofing**: Design Detection class and IO utilities so live YOLO inference can be easily plugged in later
- **Type Safety**: All functions and classes must have type annotations
- **Documentation**: Comprehensive docstrings following PEP 257
- **Testing**: Write tests for core geometric correction logic before building UI

## Core Logic Flow

1. **Input**: Read detections from JSON/CSV (format: `[x_center, y_center, width, height, confidence]`)
2. **Row Extraction**: Use RANSACRegressor to iteratively find linear rows
3. **Parameter Estimation**: Calculate median spacing (pitch) and row angle per row
4. **Infilling**: Insert virtual piles at gaps that are multiples of median spacing (mark as `RECOVERED`)
5. **Filtering**: Reject outliers far from rows with low confidence (mark as `REJECTED`)
6. **Visualization**: Display original (green), recovered (yellow dashed), rejected (red X)

## Testing Instructions

- Run all tests: `pytest tests/`
- Run specific test file: `pytest tests/test_geometric_corrector.py`
- Run with coverage: `pytest --cov=src tests/`
- All tests must pass before merging

## Code Style

- Run Ruff: `ruff check src/ tests/`
- Auto-fix: `ruff check --fix src/ tests/`
- Format imports: `ruff check --select I --fix src/ tests/`

## UI Development Notes

- Use Streamlit's file uploader for image and label JSON
- Implement toggle/checkbox for enabling/disabling geometric correction
- Use matplotlib or Plotly for visualization with proper color coding
- Display statistics panel with counts (Total, Recovered, Rejected)

## Future Considerations

- Design should allow easy replacement of file input with live YOLO inference function
- Consider adding export functionality for corrected detections
- May need to handle edge cases: curved rows, rotated images, variable grid orientations



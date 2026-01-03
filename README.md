# Solar Pile Counting & Construction Monitoring System

A Python application that performs geometric post-processing on raw YOLO+SAHI detection results from drone orthophotos to correct false negatives (missed piles) and false positives (rocks mistaken for piles) using the knowledge that solar piles are installed in strict, regular linear grids.

## Features

- **Geometric Correction Engine**: Uses RANSAC regression to identify linear rows of solar piles
- **Automatic Infilling**: Recovers missed piles by detecting gaps in regular grid patterns
- **Outlier Filtering**: Rejects false positives that don't fit the grid structure
- **Interactive UI**: Streamlit-based interface with adjustable parameters and real-time visualization

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

## Usage

### Run the Streamlit App

```bash
streamlit run app.py
```

### Input Format

The application expects:
- **Image file**: PNG/JPG orthophoto image
- **Detection JSON/CSV**: Detection results in SAHI format

JSON format example:
```json
{
  "detections": [
    {
      "x_center": 100.5,
      "y_center": 200.3,
      "width": 15.2,
      "height": 15.8,
      "confidence": 0.85
    },
    ...
  ]
}
```

CSV format (with headers):
```
x_center,y_center,width,height,confidence
100.5,200.3,15.2,15.8,0.85
...
```

## Project Structure

```
SolarGeoFix/
├── src/
│   ├── models/
│   │   └── detection.py          # Detection data class
│   ├── processing/
│   │   └── geometric_corrector.py # Core geometric correction logic
│   └── utils/
│       └── io.py                  # File I/O utilities
├── app.py                         # Streamlit UI
├── tests/                         # Unit tests
└── pyproject.toml                 # Project configuration
```

## Development

### Run Tests

```bash
pytest tests/
```

### Code Style

```bash
ruff check src/ tests/
ruff check --fix src/ tests/
```

## License

MIT



# Contributing to LSTM Stock Price Predictor

Thank you for your interest in contributing to the LSTM Stock Price Predictor project! This document provides guidelines and information for contributors.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Environment](#development-environment)
- [Project Structure](#project-structure)
- [Development Workflow](#development-workflow)
- [Code Style and Standards](#code-style-and-standards)
- [Testing](#testing)
- [API Development](#api-development)
- [Docker Development](#docker-development)
- [Submitting Changes](#submitting-changes)
- [Reporting Issues](#reporting-issues)

## 🤝 Code of Conduct

This project follows a code of conduct to ensure a welcoming environment for all contributors. Please be respectful and constructive in all interactions.

## 🚀 Getting Started

### Prerequisites

- **Python 3.9+**
- **Docker Desktop** (for containerized development)
- **Git**

### Quick Setup

1. **Fork and Clone the Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/fiap_5mlt_tc4.git
   cd fiap_5mlt_tc4
   ```

2. **Set up Development Environment**
   ```bash
   # Create virtual environment
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate

   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   # Start all services with Docker
   docker-compose up --build -d

   # Or run locally
   uvicorn api.app:app --reload --port 8000
   ```

## 🏗️ Development Environment

### Local Development Setup

```bash
# Install all dependencies
pip install -r requirements.txt

# Install development tools
pip install black flake8 mypy pytest pytest-asyncio

# Run the API locally
uvicorn api.app:app --reload --port 8000
```

### Docker Development Setup

```bash
# Start all services
docker-compose up --build -d

# View logs
docker-compose logs -f app

# Access container shell
docker-compose exec app bash
```

## 📁 Project Structure

```
fiap_5mlt_tc4/
├── api/
│   └── app.py                 # FastAPI application
├── src/
│   ├── __init__.py            # Package initialization
│   ├── data_collection/       # Data collection modules
│   ├── models/                # PyTorch model architectures
│   ├── preprocessing/         # Data preprocessing pipeline
│   └── training/              # Training pipeline and utilities
├── tests/                     # Test suite
│   ├── unit/                  # Unit tests
│   └── conftest.py            # Test configuration
├── data/                      # Data storage
│   ├── raw/                   # Raw data
│   ├── processed/             # Processed data
│   ├── models/                # Saved models
│   └── cache/                 # Cached data
├── monitoring/                # Monitoring configuration
│   ├── grafana/               # Grafana dashboards
│   └── prometheus.yml         # Prometheus config
├── notebooks/                 # Jupyter notebooks
├── docker-compose.yml         # Multi-container setup
├── Dockerfile                 # Container definition
└── requirements*.txt          # Python dependencies
```

## 🔄 Development Workflow

### 1. Choose an Issue

- Check the [Issues](../../issues) tab for open tasks
- Look for issues labeled `good first issue` or `help wanted`
- Comment on the issue to indicate you're working on it

### 2. Create a Feature Branch

```bash
# Create and switch to a new branch
git checkout -b feature/your-feature-name

# Or for bug fixes
git checkout -b fix/issue-number-description
```

### 3. Make Changes

- Follow the [code style guidelines](#code-style-and-standards)
- Write tests for new functionality
- Update documentation as needed
- Ensure all tests pass

### 4. Test Your Changes

```bash
# Run the full test suite
pytest tests/

# Run with coverage
pytest --cov=src --cov=api tests/

# Run specific tests
pytest tests/unit/test_data_collection.py
```

### 5. Commit Your Changes

```bash
# Stage your changes
git add .

# Commit with a descriptive message
git commit -m "feat: add new feature description

- What was changed
- Why it was changed
- Any breaking changes"
```

## 💅 Code Style and Standards

### Python Code Style

This project uses several tools to maintain code quality:

- **Black**: Code formatting
- **Flake8**: Linting and style checking
- **MyPy**: Static type checking

### Formatting Your Code

```bash
# Format code with Black
black .

# Check for style issues with Flake8
flake8 src/ api/ tests/

# Check types with MyPy
mypy src/ api/
```

### Code Style Guidelines

- **Follow PEP 8** standards
- **Use type hints** for function parameters and return values
- **Write docstrings** for all public functions and classes
- **Keep functions small** and focused on single responsibilities
- **Use meaningful variable names**
- **Add comments** for complex logic

#### Example Function with Proper Documentation

```python
from typing import List, Optional
import torch
import torch.nn as nn

class LSTMStockPredictor(nn.Module):
    """
    LSTM model for stock price prediction.

    This model uses stacked LSTM layers to predict future stock prices
    based on historical price sequences.

    Attributes:
        input_size (int): Number of input features
        hidden_size (int): Number of hidden units in LSTM layers
        num_layers (int): Number of stacked LSTM layers
        dropout (float): Dropout probability for regularization
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2
    ) -> None:
        """
        Initialize the LSTM model.

        Args:
            input_size: Number of input features (default: 1 for price)
            hidden_size: Number of hidden units (default: 64)
            num_layers: Number of LSTM layers (default: 2)
            dropout: Dropout probability (default: 0.2)
        """
        super().__init__()
        # Implementation...
```

## 🧪 Testing

### Test Structure

- **Unit tests** in `tests/unit/` test individual components
- **Integration tests** test component interactions
- **API tests** test FastAPI endpoints

### Writing Tests

```python
import pytest
from src.preprocessing.preprocessor import StockDataPreprocessor

class TestStockDataPreprocessor:
    """Test cases for StockDataPreprocessor."""

    def test_preprocessing_pipeline(self, sample_stock_data):
        """Test the complete preprocessing pipeline."""
        preprocessor = StockDataPreprocessor()

        # Test preprocessing logic
        result = preprocessor.prepare_data(sample_stock_data)

        assert result is not None
        assert len(result) == 3  # train, val, test data
```

### Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/unit/test_preprocessing.py

# Run with coverage report
pytest --cov=src --cov-report=html tests/
```

### Test Coverage Requirements

- Maintain **80%+ code coverage**
- Test both **success and failure scenarios**
- Use **meaningful test names** and docstrings
- Mock external dependencies (APIs, databases)

## 🌐 API Development

### FastAPI Guidelines

- **Use Pydantic models** for request/response validation
- **Add comprehensive docstrings** for all endpoints
- **Handle errors gracefully** with appropriate HTTP status codes
- **Use dependency injection** for reusable components

### Endpoint Structure

```python
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

class PredictionRequest(BaseModel):
    """Request model for price prediction."""
    prices: List[float]
    window_size: Optional[int] = 60

    class Config:
        schema_extra = {
            "example": {
                "prices": [85.5, 86.2, 84.8, 87.1],
                "window_size": 60
            }
        }

@router.post("/predict", response_model=PredictionResponse)
async def predict_price(
    request: PredictionRequest,
    model_service: ModelService = Depends(get_model_service)
) -> PredictionResponse:
    """
    Predict next stock price based on historical prices.

    Uses the trained LSTM model to forecast the next price
    in the time series.
    """
    try:
        prediction = await model_service.predict(request.prices)
        return PredictionResponse(predicted_price=prediction)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### API Testing

```python
import pytest
from httpx import AsyncClient
from fastapi.testclient import TestClient

def test_predict_endpoint(client: TestClient):
    """Test the prediction endpoint."""
    request_data = {
        "prices": [85.5, 86.2, 84.8, 87.1, 88.3]
    }

    response = client.post("/predict", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], (int, float))
```

## 🐳 Docker Development

### Building and Running

```bash
# Build the image
docker build -t stock-predictor .

# Run the container
docker run -p 8000:8000 stock-predictor

# Or use docker-compose for full stack
docker-compose up --build -d
```

### Docker Best Practices

- **Use multi-stage builds** for smaller production images
- **Don't store secrets** in Docker images
- **Use .dockerignore** to exclude unnecessary files
- **Tag images appropriately** (dev, staging, prod)

## 📝 Submitting Changes

### Pull Request Process

1. **Ensure your branch is up to date**
   ```bash
   git checkout main
   git pull origin main
   git checkout your-feature-branch
   git rebase main
   ```

2. **Run the full test suite**
   ```bash
   pytest tests/
   black . && flake8 . && mypy .
   ```

3. **Create a Pull Request**
   - Use a descriptive title
   - Provide detailed description of changes
   - Reference any related issues
   - Add screenshots for UI changes

4. **PR Template**
   ```markdown
   ## Description
   Brief description of the changes made.

   ## Type of Change
   - [ ] Bug fix
   - [ ] New feature
   - [ ] Breaking change
   - [ ] Documentation update

   ## Testing
   - [ ] Unit tests added/updated
   - [ ] Integration tests added/updated
   - [ ] Manual testing completed

   ## Screenshots (if applicable)
   Add screenshots to help reviewers understand the changes.
   ```

### Commit Message Guidelines

Follow conventional commit format:

```
type(scope): description

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes
- `refactor`: Code refactoring
- `test`: Test additions/changes
- `chore`: Maintenance tasks

**Examples:**
```
feat: add support for multiple stock symbols
fix: resolve memory leak in data preprocessing
docs: update API endpoint documentation
test: add unit tests for LSTM model
```

## 🐛 Reporting Issues

### Bug Reports

When reporting bugs, please include:

- **Clear title** describing the issue
- **Steps to reproduce** the problem
- **Expected behavior** vs actual behavior
- **Environment details** (OS, Python version, etc.)
- **Error messages** and stack traces
- **Screenshots** if applicable

### Feature Requests

For new features, please provide:

- **Clear description** of the proposed feature
- **Use case** and why it's needed
- **Proposed implementation** if you have ideas
- **Mockups or examples** if applicable

## 📞 Getting Help

- **Documentation**: Check the [README.md](README.md) first
- **Issues**: Search existing issues before creating new ones
- **Discussions**: Use GitHub Discussions for questions
- **Code Review**: Be open to feedback and iterate on suggestions

## 🎉 Recognition

Contributors will be recognized in the project README and release notes. Thank you for helping make this project better!

---

Happy contributing! 🚀

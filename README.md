# 📈 LSTM Stock Price Predictor

**Tech Challenge Phase 4 - FIAP ML Engineering**

A deep learning solution for stock price prediction using LSTM neural networks, deployed as a RESTful API.

---

## 🎯 Project Overview

This project implements a complete machine learning pipeline for predicting stock prices using Long Short-Term Memory (LSTM) neural networks. The solution includes:

- **Data Collection**: Historical stock data from Yahoo Finance with intelligent CSV caching
- **LSTM Model**: PyTorch-based neural network for time series prediction
- **REST API**: FastAPI application with Swagger docs for predictions and training
- **Model Training**: API endpoints for training new models with progress monitoring and smart data reuse
- **Observability**: SigNoz for distributed tracing, metrics, and logs
- **MLflow**: Experiment tracking and model versioning

---

## 🚀 Quick Start

### Prerequisites

- Docker Desktop installed and running
- Docker Compose (included with Docker Desktop)

### 1. Clone and Start Services

```bash
cd fiap_5mlt_tc4
docker-compose up --build -d
```

### 2. Train the Model

**Option A: Use the Training API (Recommended)**

Use the REST API to train models with full monitoring, Swagger documentation, and intelligent data reuse:

```bash
# Train a model using the API
curl -X POST "http://localhost:8000/api/v1/training/start" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -d '{
    "symbol": "DIS",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31",
    "window_size": 60,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "activation": null,
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": 32,
    "early_stopping_patience": 10
  }'
```

**Option B: Use the Jupyter Notebook**

Open Jupyter at http://localhost:8888 and run the `exploration.ipynb` notebook.

**Option C: Direct Python Script**

Run training directly via Python:

```bash
docker-compose exec app python -c "
from src.data_collection.collector import StockDataCollector
from src.preprocessing import ModularStockDataPreprocessor, PreprocessingConfig
from src.models import LSTMStockPredictor
from src.training import StockModelTrainer, TrainingConfig

# Collect data
collector = StockDataCollector(symbol='DIS', start_date='2018-01-01', end_date='2024-12-31')
df = collector.fetch_or_load_data(save_path='data/raw/DIS_stock_data.csv')

# Preprocess
config = PreprocessingConfig(
    feature_columns=['Close'],
    target_column='Close',
    sequence_window_size=60
)
preprocessor = ModularStockDataPreprocessor(config)
train_data, val_data, test_data, _, _ = preprocessor.prepare_data(df)
preprocessor.save('data/models/preprocessor.pkl')

# Train
X_train, y_train = train_data
X_val, y_val = val_data

# Create model
model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=64, num_layers=2, dropout=0.2)

# Create trainer with configuration
training_config = TrainingConfig(epochs=100, batch_size=32)
trainer = StockModelTrainer(model=model, config=training_config)

# Train the model
result = trainer.train(X_train, y_train, X_val, y_val, model_save_path='data/models/lstm_model.pth')
print(f'Training complete! Best val loss: {result.best_val_loss:.6f}')
"
```

### 3. Access the Services

- **API**: http://localhost:8000
- **Swagger Docs**: http://localhost:8000/docs
- **SigNoz**: http://localhost:8080

### 4. Authentication

The API requires authentication for protected endpoints. Use the following credentials:

- **Username**: `admin`
- **Password**: `fiap2026`

#### Getting Started with Authentication

1. **Login to get a JWT token**:
```bash
curl -X POST "http://localhost:8000/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "fiap2026"}'
```

2. **Use the token in API requests**:
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prices": [85.5, 86.2, 84.8, 87.1, 88.3, 86.9, ...]}'
```

3. **Access Swagger UI**: Visit http://localhost:8000/docs and click "Authorize" to enter your Bearer token.

**Note**: The root endpoint (`/`) and authentication endpoints (`/api/v1/auth/*`) are publicly accessible. All other endpoints require authentication.

---

## 📡 API Endpoints

All API endpoints are versioned under `/api/v1/`.

### Authentication

#### Login
```bash
POST /api/v1/auth/login
```
Authenticate user and return JWT token.

**Request Body**:
```json
{
  "username": "admin",
  "password": "fiap2026"
}
```

**Response**:
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

#### Get Current User
```bash
GET /api/v1/auth/me
Authorization: Bearer <token>
```
Get information about the currently authenticated user.

### Health Check
```bash
GET /api/v1/health
```

### Model Information
```bash
GET /api/v1/model/info
```

### Make Prediction
```bash
POST /api/v1/predict
Content-Type: application/json
Authorization: Bearer <token>

{
    "prices": [
        85.5, 86.2, 84.8, 87.1, 88.3, 86.9, 89.2, 90.1, 88.7, 91.3,
        92.4, 90.8, 93.1, 94.2, 92.6, 95.3, 96.1, 94.8, 97.2, 98.3,
        96.9, 99.1, 100.2, 98.7, 101.3, 102.1, 100.6, 103.2, 104.3, 102.8,
        105.1, 106.2, 104.7, 107.3, 108.1, 106.8, 109.2, 110.3, 108.9, 111.1,
        112.2, 110.7, 113.3, 114.1, 112.6, 115.2, 116.3, 114.8, 117.1, 118.2,
        116.7, 119.3, 120.1, 118.6, 121.2, 122.3, 120.8, 123.1, 124.2, 122.7
    ]
}
```

**Response:**
```json
{
    "predicted_price": 106.42,
    "input_prices_count": 60,
    "window_size": 60,
    "training_id": "DIS_20241216_103000",
    "timestamp": "2024-12-16T10:30:00"
}
```

The `training_id` field identifies which trained model was used for the prediction.

### Stock Information
```bash
GET /api/v1/stock/{symbol}/info
Authorization: Bearer <token>
```

Returns basic information about a stock symbol and data availability.

**Example:**
```bash
GET /api/v1/stock/AAPL/info
```

**Response:**
```json
{
    "symbol": "AAPL",
    "name": "Apple Inc.",
    "sector": "Technology",
    "industry": "Consumer Electronics",
    "currency": "USD",
    "exchange": "NMS",
    "data_available": true,
    "data_points": 1512
}
```

### Data Collection
```bash
POST /api/v1/data/collect
Content-Type: application/json
Authorization: Bearer <token>

{
    "provider": "auto",
    "symbol": "AAPL",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31",
    "save_path": null,
    "overwrite": false
}
```

Collect historical stock data and save it to a CSV file. This endpoint fetches data from Yahoo Finance (or Stooq as fallback) and saves it for future use.

**Parameters:**

**Required:**
- `symbol`: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')
- `start_date`: Start date for data collection in 'YYYY-MM-DD' format
- `end_date`: End date for data collection in 'YYYY-MM-DD' format

**Optional (with defaults):**
- `provider`: Data provider ('auto', 'yahoo', 'stooq') - default: 'auto'
- `save_path`: Custom path for CSV file (defaults to data/raw/{symbol}_stock_data.csv) - default: null
- `overwrite`: Whether to overwrite existing CSV file - default: false

**Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/data/collect" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -d '{
    "symbol": "AAPL",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31"
  }'
```

**Response:**
```json
{
    "success": true,
    "message": "Data collected successfully for AAPL",
    "data": {
        "symbol": "AAPL",
        "start_date": "2018-01-01",
        "end_date": "2024-12-31",
        "data_points": 1512,
        "columns": ["Date", "Open", "High", "Low", "Close", "Volume"],
        "save_path": "data/raw/AAPL_stock_data.csv"
    },
    "collection_time": 2.34,
    "timestamp": "2024-12-16T10:30:00"
}
```

### Training Status
```bash
GET /api/v1/training/status
Authorization: Bearer <token>
```

Check the status of any ongoing training job.

**Response:**
```json
{
    "status": "training",
    "progress": 65.5,
    "current_epoch": 66,
    "total_epochs": 100,
    "best_val_loss": 0.000234,
    "train_loss": 0.000189,
    "val_loss": 0.000245,
    "evaluation_metrics": {
        "MAE": 0.0123,
        "RMSE": 0.0156,
        "MAPE": 0.0234,
        "R2": 0.9876
    },
    "training_id": "DIS_20241216_103000",
    "timestamp": "2024-12-16T10:30:00"
}
```

### Start Training
```bash
POST /api/v1/training/start
Content-Type: application/json
Authorization: Bearer <token>

{
    "symbol": "DIS",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31",
    "window_size": 60,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": 32,
    "early_stopping_patience": 10
}
```

**Smart Data Loading**: The training endpoint automatically checks for existing CSV files at `data/raw/{symbol}_stock_data.csv` before fetching from providers. If a CSV exists and covers the requested date range, it loads the data instantly instead of making API calls. If no suitable CSV exists, it fetches fresh data from Yahoo Finance (or Stooq as fallback) and saves it to CSV for future reuse.

**Minimal Example (Required fields only):**
```bash
curl -X POST "http://localhost:8000/api/v1/training/start" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -d '{
    "symbol": "AAPL",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31"
  }'
```

**Example with Custom Data Path:**
```bash
curl -X POST "http://localhost:8000/api/v1/training/start" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -d '{
    "symbol": "DIS",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31",
    "save_path": "data/experiments/training_run_2024.csv",
    "overwrite": true
  }'
```

**Parameters:**

**Required:**
- `symbol`: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')
- `start_date`: Start date for data collection in 'YYYY-MM-DD' format
- `end_date`: End date for data collection in 'YYYY-MM-DD' format

**Optional (with defaults):**
- `provider`: Data provider ('auto', 'yahoo', 'stooq') - default: 'auto'
- `window_size`: Historical window size in days (10-365) - default: 60
- `hidden_size`: LSTM hidden units (32-512) - default: 64
- `num_layers`: Number of LSTM layers (1-4) - default: 2
- `dropout`: Dropout rate for regularization (0.0-0.5) - default: 0.2
- `activation`: Output activation function ('sigmoid', 'relu', 'tanh', 'leaky_relu', 'elu', 'selu', 'gelu', 'softplus', or null for linear) - default: null
- `learning_rate`: Learning rate for optimizer (0.0001-0.1) - default: 0.001
- `epochs`: Maximum training epochs (10-1000) - default: 100
- `batch_size`: Training batch size (8-256) - default: 32
- `early_stopping_patience`: Epochs to wait before early stopping (5-50) - default: 10
- `save_path`: Custom path for CSV data file (defaults to data/raw/{symbol}_stock_data.csv) - default: null
- `overwrite`: Whether to overwrite existing CSV file when saving newly fetched data - default: false

**Response:**
```json
{
    "success": true,
    "message": "Model trained successfully for DIS",
    "model_saved": true,
    "preprocessor_saved": true,
    "data_stats": {
        "total_samples": 1512,
        "training_samples": 908,
        "validation_samples": 181,
        "test_samples": 181,
        "features": 1,
        "window_size": 60
    },
    "training_history": {
        "train_loss": [0.045, 0.023, 0.012, ...],
        "val_loss": [0.034, 0.018, 0.009, ...],
        "best_epoch": 87
    },
    "model_configuration": {
        "input_size": 1,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.2
    },
    "training_duration": 45.67,
    "timestamp": "2024-12-16T10:30:00"
}
```

## ⚠️ Current Limitations

### Single Model Storage
The current system only supports **one trained model at a time**. Each training run overwrites the existing model files:

- Model: `data/models/lstm_model.pth`
- Preprocessor: `data/models/preprocessor.pkl`

**Impact**: Training with a different stock symbol (e.g., DIS) will overwrite the previously trained model (e.g., AAPL). The API will then use the most recently trained model for all predictions, regardless of the stock symbol.

### Suggested Improvements
To properly support multiple stock symbols, the system should be enhanced with:

1. **Symbol-specific model storage**: Include the stock symbol in filenames (e.g., `lstm_model_AAPL.pth`, `lstm_model_DIS.pth`)

2. **Model registry**: Implement a registry system to manage multiple models for different stocks

3. **Symbol-aware predictions**: Allow the prediction API to specify which model's symbol to use for predictions

### Prometheus Metrics
```bash
GET /api/v1/metrics
```

Additional training metrics available:
- `training_jobs_total` - Total training jobs initiated
- `training_duration_seconds` - Training job duration
- `training_success_total` - Successful training jobs
- `training_failure_total` - Failed training jobs

---

## 🏗️ Project Structure

```
fiap_5mlt_tc4/
├── api/                          # API layer (FastAPI)
│   ├── app.py                    # FastAPI application entry point
│   ├── core/                     # Core utilities
│   │   ├── __init__.py
│   │   ├── config.py             # Centralized configuration
│   │   ├── dependencies.py       # FastAPI dependencies (auth)
│   │   ├── metrics.py            # Prometheus metrics
│   │   └── state.py              # Global state management
│   ├── routes/                   # API route modules
│   │   ├── __init__.py
│   │   ├── auth.py               # Authentication endpoints
│   │   ├── data.py               # Data collection endpoints
│   │   ├── health.py             # Health check endpoints
│   │   ├── prediction.py         # Prediction endpoints
│   │   └── training.py           # Training endpoints
│   ├── schemas/                  # Pydantic schemas
│   │   ├── __init__.py
│   │   ├── auth.py               # Authentication models
│   │   ├── data.py               # Data collection models
│   │   ├── health.py             # Health check models
│   │   ├── prediction.py         # Prediction models
│   │   └── training.py           # Training models
│   └── services/                 # Business logic services
│       ├── __init__.py
│       └── auth.py               # Authentication service
├── src/                          # Main source code (modular architecture)
│   ├── __init__.py               # Package initialization with logging
│   ├── data_collection/          # Data collection module
│   │   ├── __init__.py
│   │   ├── cache.py              # Data caching functionality
│   │   ├── collector.py          # Main data collection orchestrator
│   │   ├── config.py             # Configuration classes
│   │   ├── dto.py                # Data transfer objects
│   │   ├── exceptions.py         # Data collection exceptions
│   │   └── providers/            # Data provider implementations
│   │       ├── __init__.py
│   │       ├── base.py           # Base provider interface
│   │       ├── stooq_adapter.py  # Stooq data provider
│   │       └── yahoo_adapter.py  # Yahoo Finance provider
│   ├── models/                   # Neural network models
│   │   ├── __init__.py
│   │   ├── base.py               # Base model classes
│   │   ├── lstm.py               # LSTM model implementation
│   │   └── utils.py              # Model utilities
│   ├── preprocessing/            # Data preprocessing pipeline
│   │   ├── __init__.py
│   │   ├── config.py             # Preprocessing configuration
│   │   ├── data_cleaning.py      # Data cleaning utilities
│   │   ├── preprocessor.py       # Main preprocessor class
│   │   ├── scaling.py            # Feature scaling
│   │   ├── sequence_creation.py  # Sequence generation
│   │   └── validation.py         # Data validation
│   └── training/                 # Training pipeline and utilities
│       ├── __init__.py
│       ├── callbacks/            # Training callbacks
│       │   ├── __init__.py
│       │   ├── base.py           # Base callback interface
│       │   ├── checkpoint.py     # Model checkpointing
│       │   ├── early_stopping.py # Early stopping callback
│       │   └── progress.py       # Progress tracking
│       ├── config.py             # Training configuration
│       ├── dto.py                # Training data objects
│       ├── evaluate.py           # Model evaluation utilities
│       ├── model_registry.py     # Model registry functionality
│       ├── trackers/             # Experiment tracking
│       │   ├── __init__.py
│       │   ├── base.py           # Base tracker interface
│       │   ├── mlflow_tracker.py # MLflow tracking
│       │   └── noop_tracker.py   # No-op tracker for testing
│       └── trainer.py            # Main training orchestrator
├── data/                         # Data directory
│   ├── models/                   # Saved models and preprocessors (.gitkeep)
│   ├── processed/                # Intermediate processed data (.gitkeep)
│   └── raw/                      # Raw collected CSV data (.gitkeep)
├── resources/                    # Postman collections and environments
│   ├── FIAP Deep Learning.postman_collection.json
│   ├── FIAP-Local.postman_environment.json
│   └── terraform/                # Infrastructure as Code (Digital Ocean)
│       ├── .gitignore            # Terraform git ignore rules
│       ├── main.tf               # Main resources (Droplet, Firewall)
│       ├── outputs.tf            # Output values
│       ├── providers.tf          # Provider configuration
│       ├── README.md             # Terraform documentation
│       ├── terraform.tfvars.example  # Example variables file
│       └── variables.tf          # Input variables
├── signoz/                       # SigNoz observability configuration
│   ├── clickhouse/               # ClickHouse configuration files
│   │   ├── cluster.xml
│   │   ├── config.xml
│   │   ├── custom-function.xml
│   │   ├── users.xml
│   │   └── user_scripts/         # ClickHouse user scripts
│   │       └── histogramQuantile
│   ├── otel-collector-config.yaml
│   ├── otel-collector-opamp-config.yaml
│   └── prometheus.yml
├── tests/                        # Test suite
│   ├── conftest.py               # Test configuration and fixtures
│   └── unit/                     # Unit tests
│       ├── test_data_collection.py
│       ├── test_models.py
│       ├── test_preprocessing.py
│       └── test_training.py
├── logs/                         # Application logs (.gitkeep)
├── .env.example                  # Environment variables example
├── .gitignore                    # Git ignore rules
├── CONTRIBUTING.md               # Contribution guidelines
├── LICENSE                       # Project license
├── SECURITY.md                   # Security policy and guidelines
├── pytest.ini                    # Pytest configuration
├── docker-compose.yml            # Multi-container setup
├── Dockerfile                    # Docker image definition
├── requirements.txt              # All dependencies
├── requirements-api.txt          # API runtime dependencies
├── requirements-train.txt        # Training dependencies
├── test_activation.py            # Activation function tests
├── test_model_registry.py        # Model registry tests
├── test_openapi_schema.py        # OpenAPI schema tests
└── validate_preprocessing.py     # Preprocessing validation script
```

---

## 📚 Additional Documentation

- **[LICENSE](LICENSE)** - Project license information
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Contribution guidelines, development workflow, and coding standards
- **[SECURITY.md](SECURITY.md)** - Security policy, vulnerability reporting, and security considerations
- **[pytest.ini](pytest.ini)** - Pytest configuration for testing


---

## 🔧 Development

### Local Setup (without Docker)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run API
uvicorn api.app:app --reload --port 8000
```

### Docker Commands

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f app

# Stop services
docker-compose down

# Rebuild after code changes
docker-compose up --build -d

# Access container shell
docker-compose exec app bash
```

---

## 📊 Model Architecture

The LSTM model consists of:

- **Input Layer**: Accepts sequences of stock prices
- **LSTM Layers**: 2 stacked LSTM layers with 64 hidden units
- **Dropout**: 20% dropout for regularization
- **Output Layer**: Dense layer predicting next price

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Window Size | 60 days |
| Hidden Size | 64 |
| Num Layers | 2 |
| Dropout | 0.2 |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Early Stopping | 15 epochs patience |

---

## 📈 Metrics

The model is evaluated using:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Square Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R²** (Coefficient of Determination)

---

## 🔍 Observability with SigNoz

The application uses OpenTelemetry for observability, sending traces, metrics, and logs to SigNoz. The complete SigNoz stack is included in the docker-compose.yml.

### Running the Stack

Start all services (app + SigNoz):

```bash
docker-compose up -d
```

### Access Points

- **API**: http://localhost:8000
- **SigNoz UI**: http://localhost:8080
- **OTEL Collector gRPC**: localhost:4317
- **OTEL Collector HTTP**: localhost:4318

### SigNoz Stack Components

| Service | Description |
|---------|-------------|
| `signoz` | SigNoz Query Service and UI |
| `signoz-otel-collector` | OpenTelemetry Collector |
| `signoz-clickhouse` | ClickHouse database for traces/metrics/logs |
| `signoz-zookeeper` | Coordination service for ClickHouse |

### Available Telemetry

**Traces:**
- HTTP request traces with timing and status
- Database queries and external API calls
- Training pipeline execution

**Metrics (via OpenTelemetry):**
- `http_requests_total` - Total HTTP requests
- `http_request_duration_seconds` - Request latency
- `predictions_total` - Total predictions made
- `prediction_duration_seconds` - Prediction latency
- `training_jobs_total` - Training jobs initiated
- `training_duration_seconds` - Training duration

**Logs:**
- Application logs with structured context
- Training progress logs
- Error and exception logs

### Distributed Tracing Spans

The application includes detailed custom spans for training and prediction pipelines, enabling deep observability into ML operations.

#### Training Pipeline Spans

```
training.pipeline                    # Parent span for entire training process
├── training.data_collection         # Stock data fetching
├── training.preprocessing           # Data preparation and splitting
├── training.model_initialization    # LSTM model and trainer setup
├── training.training_loop           # Main training loop
│   └── training.epoch              # Per-epoch operations (repeated)
│       ├── training.epoch.train    # Forward pass and backpropagation
│       └── training.epoch.validate # Validation step
├── training.evaluation              # Model evaluation on test set
└── training.save_model              # Model and preprocessor persistence
```

| Span | Key Attributes |
|------|----------------|
| `training.pipeline` | `training.id`, `training.symbol`, `training.epochs`, `training.batch_size`, `training.learning_rate`, `training.window_size`, `training.duration_seconds`, `training.success` |
| `training.data_collection` | `data.symbol`, `data.start_date`, `data.end_date`, `data.provider`, `data.rows_collected` |
| `training.preprocessing` | `preprocessing.window_size`, `preprocessing.train_samples`, `preprocessing.val_samples`, `preprocessing.test_samples` |
| `training.model_initialization` | `model.input_size`, `model.hidden_size`, `model.num_layers`, `model.dropout`, `model.parameters_count` |
| `training.training_loop` | `training.total_epochs`, `training.actual_epochs`, `training.best_val_loss`, `training.best_epoch` |
| `training.epoch` | `epoch.number`, `epoch.train_loss`, `epoch.val_loss`, `epoch.is_best` |
| `training.epoch.train` | `loss` |
| `training.epoch.validate` | `loss` |
| `training.evaluation` | `metrics.mae`, `metrics.rmse`, `metrics.mape`, `metrics.r2` |
| `training.save_model` | `save.model_path`, `save.preprocessor_path`, `save.success` |

#### Prediction Pipeline Spans

```
prediction.pipeline                  # Parent span for entire prediction
├── prediction.load_resources        # Model and preprocessor loading
├── prediction.validate_input        # Input validation
├── prediction.prepare_input         # Price array preparation
├── prediction.scale_input           # MinMax scaling
├── prediction.reshape_tensor        # Tensor creation for LSTM
├── prediction.model_inference       # LSTM forward pass
└── prediction.inverse_transform     # Output denormalization
```

| Span | Key Attributes |
|------|----------------|
| `prediction.pipeline` | `prediction.input_prices_count`, `prediction.user`, `prediction.window_size`, `prediction.predicted_price`, `prediction.latency_ms`, `prediction.model_training_id`, `prediction.success` |
| `prediction.load_resources` | `model.loaded`, `model.training_id` |
| `prediction.validate_input` | `input.prices_count`, `input.required_window_size`, `validation.passed` |
| `prediction.prepare_input` | `input.price_min`, `input.price_max`, `input.price_mean` |
| `prediction.scale_input` | `scaled.min`, `scaled.max` |
| `prediction.reshape_tensor` | `tensor.shape`, `tensor.device` |
| `prediction.model_inference` | `output.scaled_value` |
| `prediction.inverse_transform` | `output.predicted_price` |

#### Viewing Traces in SigNoz

1. Access SigNoz UI at http://localhost:8080
2. Navigate to **Traces** in the left sidebar
3. Filter by service name: `lstm-stock-predictor`
4. Click on a trace to see the full span hierarchy
5. Use the **Attributes** tab to inspect span attributes

### Customizing OTEL Endpoint

To use an external SigNoz instance instead of the bundled one:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://your-signoz-host:4318
docker-compose up -d app
```

---

## 🏗️ Infrastructure as Code (Terraform)

The project includes Terraform scripts for provisioning infrastructure on Digital Ocean.

### Quick Deploy

```bash
cd resources/terraform

# Configure your Digital Ocean token
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your DO API token

# Initialize and apply
terraform init
terraform plan
terraform apply
```

### Resources Provisioned

| Resource | Description |
|----------|-------------|
| **Droplet** | Ubuntu 24.04 VM with Docker pre-installed |
| **Firewall** | Rules for SSH, HTTP/S, API (8000), SigNoz (8080) |
| **SSH Key** | Managed SSH key for secure access |
| **Project** | Organization in Digital Ocean console |

### Recommended Droplet Sizes

| Size | vCPUs | RAM | Price | Use Case |
|------|-------|-----|-------|----------|
| `s-2vcpu-4gb` | 2 | 4GB | $24/mo | Development / Testing |
| `s-4vcpu-8gb` | 4 | 8GB | $48/mo | Production |
| `s-8vcpu-16gb` | 8 | 16GB | $96/mo | Heavy training workloads |

### Post-Deployment

After `terraform apply`:

```bash
# SSH into the server
ssh root@$(terraform output -raw droplet_ip)

# Clone and start the application
cd /opt/lstm-stock-predictor
git clone <your-repo-url> .
cp .env.example .env
docker compose up -d
```

For detailed instructions, see [`resources/terraform/README.md`](resources/terraform/README.md).

---

## 🧪 Testing

```bash
# Run tests
docker-compose exec app pytest tests/

# Run with coverage
docker-compose exec app pytest --cov=src --cov=api tests/

# Run specific test modules
docker-compose exec app pytest tests/unit/test_data_collection.py
docker-compose exec app pytest tests/unit/test_models.py
docker-compose exec app pytest tests/unit/test_preprocessing.py
docker-compose exec app pytest tests/unit/test_training.py
```

### Test Coverage

The test suite covers all modular components with comprehensive unit tests:

- **Data Collection (`tests/unit/test_data_collection.py`)**: Tests for `src/data_collection/` module covering:
  - Stooq and Yahoo Finance provider adapters
  - Stock data collector functionality
  - CSV parsing, date filtering, and sorting
  - Provider routing and auto-fallback behavior
  - Data caching and save operations

- **Models (`tests/unit/test_models.py`)**: Tests for `src/models/` module covering:
  - LSTMStockPredictor initialization and forward pass
  - Different activation functions (sigmoid, relu, tanh, etc.)
  - Model configuration and parameter validation
  - Model utilities (save/load/export to TorchScript)
  - Model registry functionality

- **Preprocessing (`tests/unit/test_preprocessing.py`)**: Tests for `src/preprocessing/` module covering:
  - Modular data preprocessor pipeline
  - Data cleaning (outlier detection, missing values)
  - Feature scaling (MinMax, Standard, Robust scalers)
  - Sequence creation and windowing
  - Data validation and quality checks

- **Training (`tests/unit/test_training.py`)**: Tests for `src/training/` module covering:
  - Training loop and parameter updates
  - DataLoader shapes and data types
  - Training configuration and callbacks
  - Early stopping and model checkpointing
  - MLflow and experiment tracking integration

### Test Design Principles

- **Offline by default**: All network calls are mocked (no live Yahoo/Stooq requests)
- **Isolated MLflow runs**: Tests use temporary local MLflow stores to avoid polluting your repository
- **Comprehensive coverage**: Tests verify both happy paths and edge cases
- **Modular testing**: Each module is tested independently with proper mocking
- **Deep validation**: Ensures model weights are properly restored using deep-cloned tensors

---

## 📚 Technologies

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch 2.0 |
| API Framework | FastAPI |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Experiment Tracking | MLflow |
| Visualization | Matplotlib, Seaborn, Plotly |
| Data Source | yfinance |
| Observability | SigNoz (OpenTelemetry) |
| Containerization | Docker + Docker Compose |

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project is developed as part of FIAP ML Engineering Tech Challenge Phase 4.

---

## 👥 Authors

Ricardo Mendes & Rodrigo Zanel

---

## ⚠️ Disclaimer

This project is for educational purposes only. Stock price predictions should not be used as financial advice. Financial markets are inherently unpredictable, and past performance does not guarantee future results.

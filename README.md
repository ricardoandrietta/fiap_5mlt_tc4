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
- **Monitoring**: Prometheus + Grafana for performance tracking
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
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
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
from src.data_collection import collect_stock_data
from src.preprocessing import StockDataPreprocessor
from src.models import LSTMStockPredictor
from src.training import StockModelTrainer, TrainingConfig

# Collect data
df = collect_stock_data('DIS', '2018-01-01', '2024-12-31', 'data/raw/DIS_stock_data.csv')

# Preprocess
from src.preprocessing import PreprocessingConfig
config = PreprocessingConfig()
config.sequence.window_size = 60
preprocessor = StockDataPreprocessor(config)
train_data, val_data, test_data, _, _ = preprocessor.prepare_data(df)
preprocessor.save('data/models/preprocessor.pkl')

# Train
X_train, y_train = train_data
X_val, y_val = val_data

# Create model
model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=64, num_layers=2, dropout=0.2)

# Create trainer with configuration
config = TrainingConfig(epochs=100, batch_size=32)
trainer = StockModelTrainer(model=model, config=config)

# Train the model
result = trainer.train(X_train, y_train, X_val, y_val, model_save_path='data/models/lstm_model.pth')
print(f'Training complete! Best val loss: {result.best_val_loss:.6f}')
"
```

### 3. Access the API

- **API**: http://localhost:8000
- **Swagger Docs**: http://localhost:8000/docs
- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090

---

## 📡 API Endpoints

### Health Check
```bash
GET /health
```

### Model Information
```bash
GET /model/info
```

### Make Prediction
```bash
POST /predict
Content-Type: application/json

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
    "timestamp": "2024-12-16T10:30:00"
}
```

### Stock Information
```bash
GET /stock/{symbol}/info
```

Returns basic information about a stock symbol and data availability.

**Example:**
```bash
GET /stock/AAPL/info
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

### Training Status
```bash
GET /training/status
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
    "timestamp": "2024-12-16T10:30:00"
}
```

### Start Training
```bash
POST /training/start
Content-Type: application/json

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
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "AAPL",
    "start_date": "2018-01-01",
    "end_date": "2024-12-31"
  }'
```

**Example with Custom Data Path:**
```bash
curl -X POST "http://localhost:8000/training/start" \
  -H "Content-Type: application/json" \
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
GET /metrics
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
├── api/
│   └── app.py                 # FastAPI application
├── src/
│   ├── __init__.py            # Package init with logging setup
│   ├── data_collection.py     # Yahoo Finance data fetcher
│   ├── preprocess.py          # Data preprocessing & scaling
│   ├── model.py               # LSTM model architecture
│   ├── train.py               # Training pipeline with MLflow
│       └── evaluate.py        # Model evaluation & visualization
├── notebooks/
│   └── exploration.ipynb      # Interactive development notebook
├── data/
│   ├── raw/                   # Raw collected data
│   ├── processed/             # Processed data & plots
│   └── models/                # Saved models & preprocessors
├── monitoring/
│   ├── prometheus.yml         # Prometheus configuration
│   └── grafana/               # Grafana dashboards
├── tests/                     # Test files
├── logs/                      # Application logs
├── docker-compose.yml         # Multi-container setup
├── Dockerfile                 # Docker image definition
├── requirements.txt           # All dependencies
├── requirements-api.txt       # API runtime dependencies
└── requirements-train.txt     # Training dependencies
```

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

## 🔍 Monitoring

### Prometheus Metrics

- `http_requests_total` - Total HTTP requests
- `http_request_duration_seconds` - Request latency
- `predictions_total` - Total predictions made
- `prediction_duration_seconds` - Prediction latency
- `model_loaded` - Model load status

### Grafana Dashboard

Access Grafana at http://localhost:3000 with credentials `admin/admin`.

Pre-configured dashboards include:
- API Request Rate
- Prediction Latency
- Error Rate
- System Resources

---

## 🧪 Testing

```bash
# Run tests
docker-compose exec app pytest tests/

# Run with coverage
docker-compose exec app pytest --cov=src --cov=api tests/
```

### What is covered

- **Data collection (Stage 1)**: Unit tests for `src/data_collection.py` covering Stooq CSV parsing, date filtering/sorting, provider routing, auto-fallback behavior, and `save_data()` output.
- **Training loop (Stage 2)**: Unit tests for `src/train.py` covering dataloader shapes/dtypes, parameter updates during training, training history contract, early stopping, and best-checkpoint restore behavior.

### Notes

- **Offline by default**: tests mock network calls (no live Yahoo/Stooq requests).
- **Isolated MLflow runs**: tests use a temporary local MLflow file store (per test run) so artifacts do not pollute your repo.
- **Best checkpoint restore**: the trainer snapshots the best model weights using deep-cloned tensors (not a shallow `state_dict().copy()`), ensuring the “restore best model” step is correct.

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
| Monitoring | Prometheus + Grafana |
| Containerization | Docker + Docker Compose |

---

## 📝 License

This project is developed as part of FIAP ML Engineering Tech Challenge Phase 4.

---

## 👥 Authors

Ricardo Mendes
Rodrigo Zanel

---

## ⚠️ Disclaimer

This project is for educational purposes only. Stock price predictions should not be used as financial advice. Financial markets are inherently unpredictable, and past performance does not guarantee future results.

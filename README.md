# 📈 Stock Price Prediction with PyTorch — LSTM, GRU, BiLSTM & Transformer

An end-to-end, production-grade machine learning project using PyTorch to forecast Amazon (AMZN) stock prices using **4 different deep learning architectures** with complete feature engineering, REST API, interactive web dashboard, and Docker deployment.

---

## 📋 Project Summary

This project showcases and compares four distinct neural network architectures used for financial time-series forecasting:

| Model | Description |
|:------|:------------|
| **LSTM** | Long Short-Term Memory — Gated Recurrent Neural Network designed to capture long-term dependencies. |
| **GRU** | Gated Recurrent Unit — A streamlined, faster version of the LSTM with fewer parameters. |
| **BiLSTM** | Bidirectional LSTM — Processes the sequence in both forward and backward directions for richer context. |
| **Transformer** | Self-Attention based architecture — Leveraging positional encoding and parallel head processing. |

### Core Features

- 🔄 **Feature Engineering**: Built-in calculations for SMA (7, 21), EMA (14), RSI (14), MACD, Bollinger Bands, and daily returns/volatility.
- 📊 **6 Evaluation Metrics**: Compares models using MSE, RMSE, MAE, MAPE, R², and Directional Accuracy.
- ⚡ **Advanced Training Loop**: Multi-feature DataLoader, Early Stopping, Learning Rate Scheduler, Gradient Clipping, and validation loops.
- 📈 **6 Diagnostic Plots**: Historical prices with indicators, training loss curve, actual vs predicted comparison, residuals, lag autocorrelation, and error-over-time scatter plots.
- 🧪 **Unit Tests**: Full suite of 21 test assertions written in `pytest`.
- 🖥️ **CLI Command Line Interface**: Run and customize parameters (epochs, lr, lookback, models) straight from the terminal.
- 🔐 **Fintech Web Dashboard**: Secure dashboard (FinVision) featuring login controls, real-time currency converters (USD/TRY), and an AI FinChat copilot with domain-restricted responses.

---

## 📁 Directory Structure

```text
stock-price-prediction/
├── .gitignore
├── docker-compose.yml                     # 🐳 Docker Compose configuration
├── api/                                   # 🌐 FastAPI REST API
│   ├── __init__.py
│   ├── main.py                            # Endpoints: /health, /models, /predict, /train
│   ├── schemas.py                         # Pydantic schemas
│   └── Dockerfile
├── dashboard/                             # 📊 Streamlit Dashboard (FinVision)
│   ├── app.py                             # Interactive interface & FinChat AI
│   └── Dockerfile
├── scripts/
│   └── train_and_save.py                  # Pipeline training script
├── data/                                  # Cached market data (CSV)
├── notebooks/
│   └── Stock_Prediction_PyTorch.ipynb     # Interactive Jupyter Notebook
├── src/
│   ├── __init__.py
│   ├── config.py                          # Config definitions (Dataclasses)
│   ├── data_loader.py                     # Data loaders and caching
│   ├── feature_engineering.py             # Feature engineering functions
│   ├── models.py                          # LSTM, GRU, BiLSTM, Transformer implementations
│   ├── train_and_evaluate.py              # Main training loop & CLI
│   ├── utils.py                           # Random seed, Early stopping, checkpoints
│   └── visualize.py                       # Visual diagnostic plots
├── results/                               # Generated diagnostic plots (PNG)
├── checkpoints/                           # Saved model checkpoints (.pt)
├── tests/
│   └── test_models.py                     # pytest files
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10+
- pip

### 1. Clone the repository and navigate to the folder
```bash
cd stock-price-prediction
```

### 2. Set up a virtual environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Running the Project

#### Train all models using default configs:
```bash
cd src
python train_and_evaluate.py
```

#### Train specific models:
```bash
python train_and_evaluate.py --models lstm gru --epochs 50 --lookback 30
```

#### View CLI parameters:
```bash
python train_and_evaluate.py --help
```

---

## 🧪 Testing

To run the unit test assertions ensuring model output dimensions, reproducibility, and parameter flow:
```bash
python -m pytest tests/ -v
```

---

## 🌐 Deployment (FastAPI + Streamlit + Docker)

### System Architecture

```mermaid
graph TB
    U["🖥️ User Client"] --> S["Streamlit Dashboard<br/>localhost:8501"]
    S --> A["FastAPI Backend<br/>localhost:8000"]
    A --> M["Checkpoints<br/>(Trained Models)"]
    A --> Y["yfinance API<br/>(Live Market Data)"]
    D["🐳 Docker Compose"] --> S
    D --> A
```

### Method 1: Local Deployment

```bash
# 1. Train the models to save best checkpoints
cd src && python train_and_evaluate.py && cd ..

# 2. Spin up the API server (Terminal 1)
cd api && uvicorn main:app --port 8000 --reload

# 3. Spin up the Streamlit interface (Terminal 2)
streamlit run dashboard/app.py
```
Open **`http://localhost:8501`** in your browser.

### Method 2: Docker Compose (One command)

Ensure your model checkpoints are generated first:
```bash
cd src && python train_and_evaluate.py && cd ..
docker-compose up --build
```
- **Streamlit Web UI**: `http://localhost:8501`
- **FastAPI OpenAPI docs (Swagger)**: `http://localhost:8000/docs`

### API Endpoint Usage

```bash
# Health Check
curl http://localhost:8000/health

# Available Models
curl http://localhost:8000/models

# Fetch Model Prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AMZN", "model": "lstm"}'

# Train Model on demand
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AMZN", "model": "gru", "epochs": 50}'
```

---

## 📄 License

This repository is licensed under the MIT License. Feel free to use and distribute it for research or education.

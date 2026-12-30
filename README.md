# StockPrediction — LSTM Based Stock Market Future Prediction System

StockPrediction is a full-stack financial analytics web application built with **Flask**, **PyTorch LSTM Deep Learning**, **yfinance**, **Chart.js**, **ReportLab**, and **MongoDB exclusively** (Community Server or MongoDB Atlas via PyMongo).

> **Disclaimer:** StockPrediction forecasts are statistical estimates derived from historical market data. They are NOT guaranteed future prices or financial advice.

---

## Key Features

- **Secure Multi-User Authentication**: Registration, login (by email or username), logout, remember-me sessions, forgot/reset password (single-use time-limited `itsdangerous` tokens), profile updates, password changes, Werkzeug password hashing, CSRF protection, and sliding-window login rate limiting.
- **MongoDB-Only Persistence**: Exclusive PyMongo integration with JSON Schema validation, unique indexes (`username`, `email`, `ticker_symbol`), TTL rate-limit records, UTC timestamps, pagination, and strict per-user `user_id` isolation.
- **Real Market Data (`yfinance`)**: Supports Indian equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`), US equities (`AAPL`, `TSLA`, `MSFT`, `GOOGL`, `AMZN`), and global indices (`^NSEI`, `^BSESN`, `^GSPC`, `^IXIC`) across `1mo` to `5y` periods.
- **Genuine PyTorch LSTM Pipeline**:
  - Multi-layer `nn.LSTM` + `nn.Dropout` + `nn.Linear` regressor
  - Configurable epochs, batch size, learning rate, hidden units, LSTM layers, lookback window (default 60 trading days), and feature mode (`Close` or `Close + SMA-5 + SMA-20`)
  - **Zero Data Leakage**: Chronological 80/20 split *before* fitting `MinMaxScaler` on training data only
  - Evaluation metrics on unseen holdout window: **MAE**, **RMSE**, **MAPE**, **R² Score**
  - Recursive multi-step future forecasting for **1, 7, 15, or 30 trading days**
- **Interactive Dashboard & Analytics**: Live MongoDB KPI cards, Chart.js historical + test-fit + forecast curves, training/validation MSE loss curves, prediction history with search/date filtering/pagination, side-by-side comparison, and delete controls.
- **Transparent Rule-Based Summary & PDF Export**: Downloadable ReportLab PDF reports with executive KPIs, embedded high-DPI Matplotlib chart, historical stats, LSTM metrics, forecast schedule table, narrative summary, and disclaimer.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons, Chart.js |
| Backend | Python 3.14, Flask 3.1, Flask-Login, Flask-WTF, Gunicorn |
| Deep Learning / ML | PyTorch (LSTM), Scikit-learn, NumPy, Pandas |
| Database | MongoDB (Community Server / Atlas), PyMongo, dnspython |
| Market Data & PDF | yfinance, ReportLab, Matplotlib |

---

## System Architecture

```text
Browser (Bootstrap 5 + Chart.js)
        │  HTTPS / CSRF-protected Forms & JSON API
        ▼
Flask App Factory (app.py)
 ├── auth/        (Register, Login, Logout, Reset, Rate Limiter)
 ├── routes/      (Dashboard, Stocks, Predictions, History, Profile)
 ├── services/    (yfinance Data, Rule-Based Analytics, ReportLab PDF)
 ├── ml/          (PyTorch StockLSTM, Preprocessing, Train, Eval, Predict)
 └── database/    (PyMongo Connection, Validators, Indexes, Repositories)
        │
        ▼
MongoDB (stockvision_ai)
 ├── users
 ├── stocks
 ├── predictions
 ├── prediction_history
 ├── model_training_history
 ├── user_activity
 └── rate_limits (TTL)
```

---

## Setup & Installation

### 1. Prerequisites
- Python 3.11+ (verified on Python 3.14.2)
- MongoDB Community Server running locally (or a MongoDB Atlas URI)

### 2. Start MongoDB (macOS Homebrew)
```bash
brew services start mongodb-community
mongosh "mongodb://localhost:27017/stockvision_ai" --eval "db.runCommand({ ping: 1 })"
```

### 3. Virtual Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and update `SECRET_KEY` and `MONGODB_URI`:

```env
FLASK_ENV=development
SECRET_KEY=<generate-a-long-random-secret>
MONGODB_URI=mongodb://localhost:27017/stockvision_ai
MONGODB_DB_NAME=stockvision_ai
ALLOW_DEV_RESET_LINK=true
```

For MongoDB Atlas:
```env
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/stockvision_ai?retryWrites=true&w=majority
```

### 5. Run the Application
Development server (automatically verifies MongoDB connection first):
```bash
python3 run.py
```

Production server with Gunicorn:
```bash
gunicorn "app:create_app('production')" --bind 0.0.0.0:8000 --workers 2 --timeout 120
```

Open `http://127.0.0.1:5000` in your browser.

---

## Running Tests

Tests run against an isolated MongoDB database (`stockvision_ai_test`) and drop only that test database cleanly on teardown:

```bash
pytest -v
```

Test suites:
- `tests/test_database.py` — MongoDB connection, unique indexes, pagination, user isolation
- `tests/test_auth.py` — Registration, duplicate prevention, password hashing, login, invalid login, rate limiting, logout, forgot/reset password, protected routes
- `tests/test_stocks.py` — Ticker validation, OHLCV normalization, analytics statistics, invalid symbol handling
- `tests/test_predictions.py` — Leak-free preprocessing, PyTorch LSTM training & metrics, recursive forecasting, MongoDB persistence, history/compare/delete, PDF generation

---

## Security Controls

- Passwords hashed via `Werkzeug` (`generate_password_hash` / `check_password_hash`)
- `Flask-WTF` CSRF protection on all forms and JSON prediction requests (`X-CSRFToken`)
- `HttpOnly`, `SameSite=Lax` cookies (`Secure` enforced in production)
- Sliding-window login & password-reset rate limiting (MongoDB-backed with TTL index)
- Safe relative-URL redirect checks on login `next` parameter
- Escaped regex queries (`re.escape`) for ticker search
- Strict `user_id` scoping on every prediction, history, training, and activity query
- `.env` excluded via `.gitignore`; no hardcoded credentials

---

## Future Scope

- Optional SMTP email integration for production password resets
- Background task queue (Celery/RQ) for long multi-epoch LSTM training jobs
- Multi-model benchmarking (GRU, BiLSTM, Transformer)
- Scheduled daily forecast evaluation tracking actual vs. predicted accuracy over time

# StockPrediction — MongoDB Database Layer

StockPrediction uses **MongoDB exclusively** (Community Server or MongoDB Atlas) via **PyMongo**. No SQL database or ORM (MySQL, PostgreSQL, SQLite, SQLAlchemy) is used anywhere in the application.

## Configuration

Set the following environment variables in `.env`:

```env
# Local MongoDB Community Server
MONGODB_URI=mongodb://localhost:27017/stockvision_ai
MONGODB_DB_NAME=stockvision_ai

# MongoDB Atlas (example)
# MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/stockvision_ai?retryWrites=true&w=majority
```

Never hardcode credentials or commit `.env`.

## Collections

| Collection | Purpose | Key Indexes |
| --- | --- | --- |
| `users` | Authenticated accounts & Werkzeug password hashes | Unique: `username`, `email` |
| `stocks` | Deduplicated stock metadata catalog | Unique: `ticker_symbol` |
| `predictions` | User-scoped LSTM forecast summaries | `(user_id, created_at)`, `ticker_symbol`, `(user_id, ticker_symbol, created_at)` |
| `prediction_history` | Compact historical, test-predicted, and actual series linked to each prediction | `(user_id, created_at)`, `(user_id, prediction_id)` |
| `model_training_history` | Epoch curves & evaluation metrics (`MAE`, `RMSE`, `MAPE`, `R²`) | `(user_id, created_at)`, `ticker_symbol` |
| `user_activity` | Audit log of logins, profile edits, predictions, and deletions | `(user_id, timestamp)` |
| `rate_limits` | Sliding-window login/reset attempt counters | Unique: `key`, TTL: `expires_at` |

## Security & Isolation

- Every query for predictions, history, training records, and activity filters strictly by `user_id` (`ObjectId`).
- All timestamps are stored as timezone-aware UTC `datetime` values.
- Regex searches escape user input with `re.escape` to prevent ReDoS/injection.
- JSON Schema validation (`validationLevel: "moderate"`) is applied to all core collections on startup.
- Duplicate raw historical datasets are avoided by storing metadata once in `stocks` and compact chart slices inside `prediction_history`.

## Verifying Local MongoDB

```bash
mongosh "mongodb://localhost:27017/stockvision_ai" --eval "db.runCommand({ ping: 1 })"
```

Expected output: `{ ok: 1 }`

On macOS with Homebrew:

```bash
brew services start mongodb-community
```

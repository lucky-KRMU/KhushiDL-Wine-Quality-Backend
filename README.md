# 🍾 Wine Quality Predictor — Backend

A Flask-based REST API that serves deep learning models for predicting the quality of red and white wines based on physicochemical properties. Models are built with **TensorFlow/Keras** and trained on the [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality).

---

## ✨ Features

- 🧠 Preloaded Keras neural network models for both red and white wine
- 🌐 CORS-enabled REST API for seamless frontend integration
- 🔬 `/predict` endpoint accepting all 11 physicochemical input features
- ✅ `/health` endpoint for server and model status checks
- ⚡ Silent inference (no console spam during predictions)
- 🔒 Robust input validation and error handling

---

## 🛠 Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Language |
| Flask 3 | Web framework |
| Flask-CORS | Cross-origin request handling |
| TensorFlow/Keras | Neural network inference |
| NumPy | Numerical computation |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- A virtual environment (included as `winenv/` — created via Linux/WSL)

### Setup

The virtual environment is a Linux-based `venv` located in the `winenv/` folder. Use **WSL** to activate and run it on Windows.

**Install dependencies into the virtual environment:**

```bash
# From WSL terminal in the Backend/ directory
./winenv/bin/pip install -r requirements.txt
```

### Running the Server

```bash
# From WSL terminal in the Backend/ directory
./winenv/bin/python app.py
```

The server will start at `http://0.0.0.0:5000` (accessible on `http://localhost:5000` from Windows).

---

## 📡 API Reference

### `GET /health`

Returns server status and whether both models are loaded.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": {
    "red": true,
    "white": true
  }
}
```

---

### `POST /predict`

Predicts wine quality from physicochemical inputs.

**Request Body (JSON):**

```json
{
  "wineType": "red",
  "fixedAcidity": "7.4",
  "volatileAcidity": "0.70",
  "citricAcid": "0.00",
  "residualSugar": "1.9",
  "chlorides": "0.076",
  "freeSulfurDioxide": "11",
  "totalSulfurDioxide": "34",
  "density": "0.9978",
  "pH": "3.51",
  "sulphates": "0.56",
  "alcohol": "9.4"
}
```

**Response:**
```json
{
  "success": true,
  "wine_type": "red",
  "predicted_quality": 5.687623023986816,
  "rounded_quality": 6
}
```

**Error Response:**
```json
{
  "error": "Missing required parameter: alcohol"
}
```

---

## 🧠 Model Architecture

Both models (red and white wine) share the same architecture:

```
Model: "sequential"
┌─────────────────────┬────────────────────┬────────────┐
│ Layer (type)        │ Output Shape       │   Param #  │
├─────────────────────┼────────────────────┼────────────┤
│ flatten (Flatten)   │ (None, 11)         │          0 │
│ dense (Dense)       │ (None, 30)         │        360 │
│ dense_1 (Dense)     │ (None, 10)         │        310 │
│ dense_2 (Dense)     │ (None, 1)          │         11 │
└─────────────────────┴────────────────────┴────────────┘
  Total params: 681 (trainable)
```

- **Input:** 11 physicochemical features
- **Output:** 1 continuous quality score (regression, 0–10 scale)

---

## 🧪 Input Attributes

All 11 features are derived from the [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality):

| # | Attribute | Unit |
|---|---|---|
| 1 | Fixed Acidity | g/dm³ |
| 2 | Volatile Acidity | g/dm³ |
| 3 | Citric Acid | g/dm³ |
| 4 | Residual Sugar | g/dm³ |
| 5 | Chlorides | g/dm³ |
| 6 | Free Sulfur Dioxide | mg/dm³ |
| 7 | Total Sulfur Dioxide | mg/dm³ |
| 8 | Density | g/cm³ |
| 9 | pH | pH |
| 10 | Sulphates | g/dm³ |
| 11 | Alcohol | % vol |

---

## 📁 Project Structure

```
Backend/
├── models/
│   ├── red_v1.keras        # Trained red wine Keras model
│   └── white_v1.keras      # Trained white wine Keras model
├── winenv/                 # Python virtual environment (Linux/WSL)
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
└── winequality.names       # Dataset feature descriptions (UCI)
```

---

## 👤 Author

**L. Pawar**

---

## 📄 Dataset & Citation

> P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
> *Modeling wine preferences by data mining from physicochemical properties.*
> In Decision Support Systems, Elsevier, 47(4):547-553. ISSN: 0167-9236.
> DOI: [10.1016/j.dss.2009.05.016](http://dx.doi.org/10.1016/j.dss.2009.05.016)

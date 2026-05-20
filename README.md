<div align="center">

# 🏥 VitalScan AI — Health Risk Predictor

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Issues](https://img.shields.io/github/issues/Arayana-sood/health-risk-predictor-ai)](https://github.com/Arayana-sood/health-risk-predictor-ai/issues)

**AI-powered web application that predicts Heart Disease, Diabetes, and Kidney Disease risk using ensemble Machine Learning — entirely in your browser, no sign-up required.**

[🔬 Try it Live](#running-locally) · [📖 API Docs](#api-reference) · [🐛 Report Bug](https://github.com/Arayana-sood/health-risk-predictor-ai/issues/new)

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Running Locally](#running-locally)
- [API Reference](#api-reference)
- [ML Models](#ml-models)
- [Dataset](#dataset)
- [Contributing](#contributing)

---

## Overview

VitalScan AI combines Logistic Regression and Random Forest classifiers in an ensemble to predict the probability of three major health conditions:

| Disease | Input Features | Model Type |
|---------|---------------|------------|
| 🩸 Diabetes | Glucose, BMI, Age, Insulin | LR + RF Ensemble |
| 🫀 Heart Disease | 13 clinical markers | LR + RF Ensemble |
| 🫘 Kidney Disease | Age, BP, Glucose, Urea, Creatinine, Haemoglobin | LR + RF Ensemble |

The frontend is a single-page HTML/JS app with dark mode, family profile switching, prediction history, analytics charts, and PDF export.

---

## Features

- 🔬 **Ensemble prediction** — Logistic Regression + Random Forest averaged probability
- 👨‍👩‍👧 **Family profiles** — track risk for multiple household members
- 🌙 **Dark / Light mode** — persistent theme preference
- 📊 **Analytics dashboard** — prediction history charts
- 📄 **PDF export** — download your risk report
- 💬 **Chatbot** — guided health awareness Q&A
- ✅ **Input validation** — clinically bounded fields (no negative glucose, impossible ages)
- 📱 **Mobile responsive** — hamburger nav for small screens

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI 0.115 |
| ML Models | scikit-learn 1.6 (LR + RF) |
| Data | pandas 2.2, numpy 1.26 |
| Frontend | Vanilla HTML/CSS/JS |
| Charts | Chart.js |
| PDF | html2pdf.js |

---

## Project Structure

```
health-risk-predictor-ai/
├── backend/
│   └── app.py              # FastAPI application (API + static file serving)
├── frontend_web/
│   ├── index.html          # Single-page app
│   ├── style.css           # Styles + mobile responsive
│   └── script.js           # App logic + hamburger nav
├── *.pkl                   # Trained model + scaler files (gitignored)
├── *.ipynb                 # Training notebooks
├── requirements.txt        # Pinned Python dependencies
└── README.md
```

---

## Running Locally

```bash
# 1. Clone
git clone https://github.com/Arayana-sood/health-risk-predictor-ai.git
cd health-risk-predictor-ai

# 2. Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Run the server
cd backend
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# 5. Open in browser
# → http://localhost:8000
```

> **Note:** The `*.pkl` model files are excluded from version control (see `.gitignore`).  
> Run the Jupyter notebooks (`*_analysis.ipynb`, `heart_disease.ipynb`, `kidney_disease.ipynb`) to regenerate them.

---

## API Reference

Interactive docs at **`http://localhost:8000/docs`** after starting the server.

### Prediction endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/predict/diabetes` | Diabetes risk prediction |
| `POST` | `/predict/heart` | Heart disease risk prediction |
| `POST` | `/predict/kidney` | Kidney disease risk prediction |

### Evaluation metrics endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/metrics/rf/{disease}` | RF evaluation metrics for one disease |
| `GET` | `/metrics/rf` | RF metrics for all three diseases |

#### Example — Diabetes prediction

```bash
curl -X POST http://localhost:8000/predict/diabetes \
  -H "Content-Type: application/json" \
  -d '{"glucose": 148, "bmi": 33.6, "age": 50, "insulin": 0}'
```

```json
{
  "prediction": 1,
  "ensemble_probability": 0.7423,
  "lr_probability": 0.6891,
  "rf_probability": 0.7955
}
```

### Input validation

All endpoints enforce clinically plausible bounds and return **HTTP 422** for invalid input:

| Field | Constraint |
|-------|-----------|
| `glucose` | `> 0`, `≤ 600` mg/dL |
| `age` | `≥ 1`, `≤ 120` years |
| `bmi` | `> 0`, `≤ 100` |
| `bp` (kidney) | `≥ 40`, `≤ 200` mm Hg |

---

## ML Models

Both classifiers are trained on an 80/20 train/test split with StandardScaler normalisation.

### Logistic Regression
- Probabilistic binary classification
- Interpretable coefficients for feature importance analysis

### Random Forest Classifier
- Ensemble of 100 decision trees
- Robust to outliers and non-linear relationships
- Evaluation metrics available at `/metrics/rf/{disease}`

### Ensemble Strategy
```
ensemble_probability = (lr_probability + rf_probability) / 2
prediction = 1 if ensemble_probability > 0.5 else 0
```

---

## Dataset

| Dataset | Source | Samples | Features |
|---------|--------|---------|----------|
| Diabetes | Pima Indians (UCI/Kaggle) | 768 | 8 |
| Heart Disease | Cleveland Heart Disease (UCI) | 303 | 13 |
| Kidney Disease | Chronic Kidney Disease (UCI) | 400 | 24 |

> ⚠️ **Disclaimer:** This application is for **educational and awareness purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push and open a PR

Please open an [issue](https://github.com/Arayana-sood/health-risk-predictor-ai/issues) before working on a large change.

---

<div align="center">
Made with ❤️ for health awareness · <a href="https://github.com/Arayana-sood/health-risk-predictor-ai">GitHub</a>
</div>

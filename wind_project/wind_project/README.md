# 🌬️ Wind Category Prediction - ML + Flask Project

## Project Overview
An end-to-end machine learning **classification** project that predicts wind categories 
(Calm, Light, Moderate, Strong, Very Strong) from weather parameters, served via a Flask web app.

---

## 📁 Project Structure
```
wind_project/
│
├── wind_data.csv           ← Dataset
├── train_model.py          ← Data preprocessing, EDA, model training & saving
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
└── Flask/                  ← Web application
    ├── windApp.py          ← Flask server (main entry point)
    ├── wind_model.sav      ← Saved ML model (generated after training)
    ├── scaler.sav          ← Saved StandardScaler
    ├── target_encoder.sav  ← Saved LabelEncoder for target
    ├── weather_encoder.sav ← Saved LabelEncoder for weather condition
    │
    ├── static/
    │   ├── eda_plots.png         ← EDA visualizations (generated)
    │   └── model_evaluation.png  ← Model evaluation plots (generated)
    │
    └── templates/
        ├── index.html        ← Home / input form
        ├── result.html       ← Prediction result page
        ├── visualizations.html ← Charts page
        └── about.html        ← Project info page
```

---

## 🚀 Setup & Run Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (run from wind_project/ folder)
```bash
python train_model.py
```
This will:
- Preprocess the data
- Generate EDA and evaluation plots in `Flask/static/`
- Save the trained model and encoders in `Flask/`

### 3. Run the Flask App
```bash
cd Flask
python windApp.py
```

### 4. Open in Browser
Navigate to: **http://localhost:5000**

---

## 🧠 ML Pipeline Summary

| Step | Description |
|------|-------------|
| Problem Type | **Classification** (5 wind categories) |
| Dataset | 25 weather records with 6 features |
| Preprocessing | Null check, Label Encoding, One-Hot Encoding, StandardScaler |
| Models Tried | Random Forest, Gradient Boosting, Decision Tree, Logistic Regression |
| Best Model | Saved automatically based on highest accuracy |
| Evaluation | Accuracy score, Classification Report, Confusion Matrix |

---

## 🌐 Web App Pages

- `/` → Input form for weather parameters
- `/predict` → POST endpoint, returns prediction result
- `/visualizations` → View EDA and model evaluation plots
- `/about` → Project description and tech stack

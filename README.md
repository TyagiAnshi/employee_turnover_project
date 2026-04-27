# Employee Turnover Predictor 📊

Machine Learning web app to predict employee attrition using **Logistic Regression** with **L1 (Lasso)** and **L2 (Ridge)** regularization.

Built with:
- Flask (REST API backend)
- Streamlit (Interactive dashboard)
- Scikit-learn for ML models

---

## Features
✅ Employee Attrition Prediction  
✅ Logistic Regression (Baseline, L1, L2)  
✅ REST API for predictions  
✅ Interactive Streamlit Dashboard  
✅ Batch CSV Predictions  
✅ Feature Importance Visualization  

---

## Project Structure

```bash
employee_turnover_predictor/
│
├── data/
│   └── generate_data.py
│
├── backend/
│   ├── train.py
│   ├── app.py
│   └── saved_models/
│
├── frontend/
│   └── app.py
│
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run Project

Generate dataset:
```bash
python data/generate_data.py
```

Train model:
```bash
python backend/train.py
```

Start Flask API:
```bash
python backend/app.py
```

Run Streamlit Dashboard:
```bash
streamlit run frontend/app.py
```

Open:

```bash
http://localhost:8501
```

---

## Models Used

- Logistic Regression (Baseline)
- Lasso Regression (L1)
- Ridge Regression (L2)

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | /api/health | Health check |
| GET | /api/models/metrics | Model metrics |
| GET | /api/features | Feature importance |
| POST | /api/predict | Single prediction |
| POST | /api/predict/batch | Batch predictions |

Example:
```bash
curl -X POST http://localhost:5000/api/predict \
-H "Content-Type: application/json" \
-d '{"Age":30,"MonthlyIncome":4000}'
```

---

## Dashboard Features

- Model Comparison Charts  
- Employee Risk Prediction  
- Batch CSV Predictions  
- Feature Importance Visualization  

---

## Tech Stack
- Python  
- Flask  
- Streamlit  
- Scikit-learn  
- Pandas  
- NumPy  
- Plotly  
- REST APIs

---

## Key Highlights
- End-to-end ML deployment project  
- Flask + Streamlit architecture  
- Multiple regularized models comparison  
- Batch and real-time predictions  
- Interactive analytics dashboard

---

## Future Improvements
- Deploy on AWS/Render
- Add more advanced models
- Real HR dataset integration

---

## License
MIT License

⭐ If you like this project, give it a star.

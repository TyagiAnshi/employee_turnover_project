📊 Employee Turnover Predictor
An end-to-end Machine Learning web application that predicts employee attrition using
Logistic Regression with L1 (Lasso) and L2 (Ridge) regularization.
Built with Flask (REST API backend) + Streamlit (interactive dashboard frontend).

🗂️ Project Structure
employee_turnover_predictor/
├── data/
│   └── generate_data.py        # Synthetic dataset generator
├── backend/
│   ├── train.py                # Model training + serialization
│   ├── app.py                  # Flask REST API (port 5000)
│   ├── employee_turnover.csv   # Generated after step 1
│   └── saved_models/           # Pickled models + metrics.json
├── frontend/
│   └── app.py                  # Streamlit dashboard (port 8501)
├── requirements.txt
└── README.md

🚀 Quick Start
1. Install dependencies
bashpip install -r requirements.txt
2. Generate the dataset
bashpython data/generate_data.py
3. Train the models
bashpython backend/train.py
4. Start the Flask API (terminal 1)
bashpython backend/app.py
5. Launch the Streamlit dashboard (terminal 2)

🔌 API Reference
MethodEndpointDescriptionGET/api/healthService health checkGET/api/models/metricsAll model evaluation metricsGET/api/features?model=LassoFeature importance (coefficients)POST/api/predict?model=RidgeSingle employee prediction (JSON)POST/api/predict/batch?model=BaselineBulk CSV prediction
Example — single prediction
bashcurl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":30,"OverTime":1,"JobSatisfaction":2,"MonthlyIncome":4000}'
Response:
json{
  "model": "Baseline",
  "prediction": 1,
  "label": "Will Leave",
  "probability": 0.7234,
  "risk_level": "High"
}

🧠 ML Architecture
ModelRegularizationSolverKey BenefitBaseline LRNonelbfgsInterpretable baselineLasso (L1)L1 (C=0.5)liblinearAutomatic feature selectionRidge (L2)L2 (C=1.0)lbfgsHandles multicollinearity
All models evaluated on:

Accuracy, Precision, Recall, F1, ROC-AUC
5-Fold Cross-Validation (F1)
Confusion Matrix

🖥️ Dashboard Pages

Model Comparison — grouped bar charts comparing all 3 models across 5 metrics
Predict Employee — interactive form with sliders → real-time prediction + gauge chart
Batch Prediction — CSV upload → bulk predictions table + downloadable results
Feature Importance — horizontal coefficient bar chart (red = risk factor, green = protective)


💼 Resume Talking Points

Built a decoupled ML system using Flask as a REST backend and Streamlit as the frontend,
demonstrating understanding of service-oriented architecture.
Implemented three regularization strategies (Baseline, L1, L2) and compared them using
5-fold cross-validation, accuracy, F1, and ROC-AUC metrics.
Designed 5 REST API endpoints handling both single and batch predictions with proper
error handling and CORS support.
Applied feature engineering with a logistic probability model to generate a realistic
synthetic dataset with ~16% turnover rate, mirroring real-world class imbalance.
Created an interactive Streamlit dashboard with 4 pages, dynamic Plotly charts,
a gauge-style risk indicator, and downloadable prediction CSVs.
Persisted trained models as pickle files with pre-computed metrics JSON to enable
zero-inference-cost metric lookups.


📦 Technologies
Python · Flask · Streamlit · scikit-learn · Plotly · pandas · NumPy · REST API · pickle

"""
generate_data.py
Generates a realistic synthetic Employee Turnover dataset.
Run once before training: python data/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 1500

age               = np.random.randint(22, 62, N)
monthly_income    = np.random.randint(2000, 20000, N)
years_at_company  = np.random.randint(0, 35, N)
job_satisfaction  = np.random.randint(1, 5, N)          # 1=low, 4=high
work_life_balance = np.random.randint(1, 5, N)
overtime          = np.random.randint(0, 2, N)           # 0=No, 1=Yes
num_companies     = np.random.randint(0, 10, N)
distance_home     = np.random.randint(1, 30, N)
environment_sat   = np.random.randint(1, 5, N)
performance_rating= np.random.randint(3, 5, N)
training_times    = np.random.randint(0, 7, N)
percent_hike      = np.random.randint(10, 26, N)
stock_option      = np.random.randint(0, 4, N)
education         = np.random.randint(1, 6, N)
job_level         = np.random.randint(1, 6, N)
years_current_role= np.clip(np.random.randint(0, years_at_company + 1, N), 0, 18)
years_last_promo  = np.clip(np.random.randint(0, years_at_company + 1, N), 0, 15)
total_work_years  = np.clip(age - 18 + np.random.randint(-2, 5, N), 0, 40)
department        = np.random.randint(0, 3, N)           # 0=HR,1=R&D,2=Sales
marital_status    = np.random.randint(0, 3, N)           # 0=Divorced,1=Married,2=Single
gender            = np.random.randint(0, 2, N)           # 0=Female,1=Male
business_travel   = np.random.randint(0, 3, N)           # 0=None,1=Rarely,2=Frequently

# Logistic probability engineered to match real-world ~16% turnover rate
log_odds = (
    -1.8
    + 1.2  * overtime
    - 0.7  * (job_satisfaction   - 1) / 3
    - 0.6  * (work_life_balance  - 1) / 3
    + 0.5  * (num_companies      / 9)
    + 0.4  * (distance_home      / 29)
    - 0.5  * (years_at_company   / 34)
    + 0.35 * (business_travel    / 2)
    - 0.4  * (monthly_income     - 2000) / 18000
    - 0.3  * (job_satisfaction   - 1) / 3 * (work_life_balance - 1) / 3  # interaction
    + 0.4  * np.random.normal(0, 1, N)   # noise
)
prob   = 1 / (1 + np.exp(-log_odds))
turnover = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    "Age":                    age,
    "MonthlyIncome":          monthly_income,
    "YearsAtCompany":         years_at_company,
    "JobSatisfaction":        job_satisfaction,
    "WorkLifeBalance":        work_life_balance,
    "OverTime":               overtime,
    "NumCompaniesWorked":     num_companies,
    "DistanceFromHome":       distance_home,
    "EnvironmentSatisfaction":environment_sat,
    "PerformanceRating":      performance_rating,
    "TrainingTimesLastYear":  training_times,
    "PercentSalaryHike":      percent_hike,
    "StockOptionLevel":       stock_option,
    "Education":              education,
    "JobLevel":               job_level,
    "YearsInCurrentRole":     years_current_role,
    "YearsSinceLastPromotion":years_last_promo,
    "TotalWorkingYears":      total_work_years,
    "Department":             department,
    "MaritalStatus":          marital_status,
    "Gender":                 gender,
    "BusinessTravel":         business_travel,
    "Employee_Turnover":      turnover,
})

out = Path(__file__).parent.parent / "backend" / "employee_turnover.csv"
df.to_csv(out, index=False)
print(f"Dataset saved → {out}  |  shape: {df.shape}  |  turnover rate: {turnover.mean():.1%}")

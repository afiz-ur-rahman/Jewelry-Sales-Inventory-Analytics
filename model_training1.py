from random import Random
from typing import Final
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error
# Load dataset
df = pd.read_csv("featured_sales.csv")
# Features and Target
FEATURES = [
    'dayofweek', 'dayofmonth', 'dayofyear',
    'month', 'year', 'quarter',
    'lag1', 'lag2', 'lag3'
]
X = df[FEATURES]
y = df['quantity']
# Time Series Split
tscv = TimeSeriesSplit(n_splits=3)
# Step 1 : Compare Base Models
models = {
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42)
}
best_model_name = ""
best_mae = float("inf")
for name, model in models.items():
    mae_scores = []
    for train, test in tscv.split(X):
        model.fit(X.iloc[train], y.iloc[train])
        pred = model.predict(X.iloc[test])
        mae = mean_absolute_error(y.iloc[test], pred)
        mae_scores.append(mae)
    print(f"\n{name} MAE Scores: {mae_scores}")
    avg_mae = sum(mae_scores) / len(mae_scores)
    print(f"{name} Average MAE : {avg_mae:.4f}")
    if avg_mae < best_mae:
        best_mae = avg_mae
        best_model_name = name
print("\nBest Base Model :", best_model_name)
# Step 2 : Tune Best Model
xgb = XGBRegressor(random_state=42)
param_grid = {
    'n_estimators': [50,100,150],
    'learning_rate': [0.01,0.1,0.2],
    'max_depth': [3,5,7],
    'min_child_weight':[1,3],
    'subsample':[0.8,1.0],
    'colsample_bytree':[0.8,1.0]
}
# GridSearchCV
grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=tscv,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)
grid.fit(X,y)
print("\nBest Parameters :", grid.best_params_)
model = grid.best_estimator_
# Final Evaluation
for train, test in tscv.split(X):
    model.fit(X.iloc[train], y.iloc[train])
    pred = model.predict(X.iloc[test])
    print("MAE :", mean_absolute_error(y.iloc[test], pred))
# Train on Full Dataset
model.fit(X,y)
# Save Model
joblib.dump(model,"sales_model1.pkl")
print("\nFinal Model Saved Successfully")
#result:
#(.venv) PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python model_training1.py
#Decision Tree MAE Scores: [1.338981954975607, 1.264690446801186, 1.1430728996898984]
#Decision Tree Average MAE : 1.2489
#Random Forest MAE Scores: [1.0946987776814967, 1.0590955031752574, 0.9791795351187259]
#Random Forest Average MAE : 1.0443
#XGBoost MAE Scores: [1.0475645065307617, 0.9983909130096436, 0.9183644652366638]
#XGBoost Average MAE : 0.9881
#Best Base Model : XGBoost
#Best Parameters : {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 3, 'min_child_weight': 1, 'n_estimators': 100, 'subsample': 0.8}
#MAE : 1.0014917850494385
#MAE : 0.9587169289588928
#MAE : 0.8943993449211121
#Final Model Saved Successfully
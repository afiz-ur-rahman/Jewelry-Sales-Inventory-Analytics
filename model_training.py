#importing libraries
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error
import joblib
# Load feature data
df = pd.read_csv("featured_sales.csv")
# Features and target
FEATURES = [
    'dayofweek', 'dayofmonth', 'dayofyear',
    'month', 'year', 'quarter',
    'lag1', 'lag2', 'lag3'
]
X = df[FEATURES]
y = df['quantity']
# Base model
xgb = XGBRegressor(random_state=42)
# Hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_child_weight': [1, 3],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}
# Time Series Cross Validation
tscv = TimeSeriesSplit(n_splits=3)
# Grid Search
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=tscv,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)
# Train Grid Search
grid_search.fit(X, y)
# Best parameters
print("Best Parameters:", grid_search.best_params_)
# Best model
model = grid_search.best_estimator_
# Evaluate using TimeSeriesSplit
for train, test in tscv.split(X):
    model.fit(X.iloc[train], y.iloc[train])
    preds = model.predict(X.iloc[test])
    print("MAE:", mean_absolute_error(y.iloc[test], preds))
# Train on full dataset
model.fit(X, y)
# Save model
joblib.dump(model, "sales_model.pkl")
print("Step 3 completed: Model trained using GridSearchCV")
#(.venv) PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python model_training.py
#Best Parameters: {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 3, 'min_child_weight': 1, 'n_estimators': 100, 'subsample': 0.8}
#MAE: 1.0014917850494385
#MAE: 0.9587169289588928
#MAE: 0.8943993449211121
#Step 3 completed: Model trained using GridSearchCV




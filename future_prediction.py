import pandas as pd
import joblib
from datetime import timedelta
# Load data and model
df = pd.read_csv("featured_sales.csv")
df['order_date'] = pd.to_datetime(df['order_date'])
model = joblib.load("sales_model.pkl")
# Predict next 7 days
future_days = 7
last_date = df['order_date'].max()
future_dates = pd.date_range(last_date + timedelta(days=1), periods=future_days)
results = []
for pizza in df['pizza_name_id'].unique():
    last_row = df[df['pizza_name_id'] == pizza].iloc[-1]
    lag1, lag2, lag3 = last_row['quantity'], last_row['lag1'], last_row['lag2']
    for date in future_dates:
        row = {
            'dayofweek': date.dayofweek,
            'dayofmonth': date.day,
            'dayofyear': date.dayofyear,
            'month': date.month,
            'year': date.year,
            'quarter': (date.month - 1) // 3 + 1,
            'lag1': lag1,
            'lag2': lag2,
            'lag3': lag3
        }
        pred = model.predict(pd.DataFrame([row]))[0]
        pred = max(0, round(pred))
        results.append([date, pizza, pred])
        lag3, lag2, lag1 = lag2, lag1, pred
future_sales = pd.DataFrame(
    results,
    columns=['date', 'pizza_name_id', 'predicted_quantity']
)
future_sales.to_csv("future_sales.csv", index=False)
print("Step 4 completed: Future sales predicted")
#Result of running the script
#(.venv) PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python future_prediction.py
#Step 4 completed: Future sales predicted
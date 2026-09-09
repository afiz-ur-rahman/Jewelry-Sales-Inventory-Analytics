import pandas as pd
# Load daily sales
df = pd.read_csv("daily_sales.csv")
df['order_date'] = pd.to_datetime(df['order_date'])
# Sort data
df = df.sort_values(['pizza_name_id', 'order_date'])
# Time-based features
df['dayofweek'] = df['order_date'].dt.dayofweek
df['dayofmonth'] = df['order_date'].dt.day
df['dayofyear'] = df['order_date'].dt.dayofyear
df['month'] = df['order_date'].dt.month
df['year'] = df['order_date'].dt.year
df['quarter'] = df['order_date'].dt.quarter
# Lag features
df['lag1'] = df.groupby('pizza_name_id')['quantity'].shift(1)
df['lag2'] = df.groupby('pizza_name_id')['quantity'].shift(2)
df['lag3'] = df.groupby('pizza_name_id')['quantity'].shift(3)
# Remove empty rows created by lag
df.dropna(inplace=True)
# Save output
df.to_csv("featured_sales.csv", index=False)
print("Step 2 completed: Feature engineering done")
#Result of running the script
#PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python feature_engineering.py
#Step 2 completed: Feature engineering done
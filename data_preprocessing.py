import pandas as pd
# STEP 1: Load pizza sales dataset (Excel file)
pizza_sales = pd.read_excel("pizza_sales.xlsx")
# STEP 2: Convert order_date correctly
pizza_sales['order_date'] = pd.to_datetime(
    pizza_sales['order_date'],
    dayfirst=True
)
# STEP 3: Convert order_time if present
pizza_sales['order_time'] = pd.to_datetime(
    pizza_sales['order_time'],
    format='%H:%M:%S',
    errors='coerce'
)
# STEP 4: Keep only required columns
pizza_sales = pizza_sales[
    ['pizza_name_id', 'quantity', 'order_date']
]
# STEP 5: Aggregate daily pizza sales
daily_sales = pizza_sales.groupby(
    ['order_date', 'pizza_name_id']
)['quantity'].sum().reset_index()
# STEP 6: Save cleaned dataset
daily_sales.to_csv("daily_sales.csv", index=False)
print("Step 1 completed: Data preprocessing done")
#Result of running the script
#PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python data_preprocessing.py
#Step 1 completed: Data preprocessing done


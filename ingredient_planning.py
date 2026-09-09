import pandas as pd
# Load future sales
sales = pd.read_csv("future_sales.csv")
# Load the correct ingredients file
ingredients = pd.read_excel("Pizza_ingredients (2).xlsx")
# Merge
merged = sales.merge(
    ingredients,
    on="pizza_name_id",
    how="left"
)
# Calculate ingredient quantity
merged["required_grams"] = (
    merged["predicted_quantity"] * merged["Items_Qty_In_Grams"]
)
# Final ingredient plan
ingredient_plan = merged.groupby(
    "pizza_ingredients"
)["required_grams"].sum().reset_index()
ingredient_plan.to_csv("ingredient_plan.csv", index=False)
print("Step 5 completed: Ingredient planning done")
#(.venv) PS C:\Users\USER\OneDrive\Desktop\domino predictive purchase> python ingredient_planning.py
#Step 5 completed: Ingredient planning done
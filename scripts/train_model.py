import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv('data/features.csv')

X = df.drop(columns=['Total'])
y = df['Total']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_mae = mean_absolute_error(y_test, lr_preds)
print(f"\nLinear Regression MAE: ${lr_mae:.2f}")

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_preds)
print(f"Random Forest MAE:    ${rf_mae:.2f}")

joblib.dump(rf, 'models/rf_model.pkl')
joblib.dump(list(X.columns), 'models/feature_names.pkl')
print("\nModels saved to models/")

plt.figure(figsize=(12, 5))
plt.plot(range(50), y_test.values[:50], label='Actual', color='steelblue', linewidth=2)
plt.plot(range(50), rf_preds[:50], label='Predicted (RF)', color='orange', linewidth=2, linestyle='--')
plt.title('Predicted vs Actual Sales (first 50 test samples)')
plt.xlabel('Sample')
plt.ylabel('Total Sales ($)')
plt.legend()
plt.tight_layout()
plt.savefig('data/predictions_chart.png')
print("Chart saved to data/predictions_chart.png")

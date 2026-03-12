import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('data/sales.csv')
df['Date'] = pd.to_datetime(df['Date'])
df['month'] = df['Date'].dt.month
df['day_of_week'] = df['Date'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
df['hour'] = pd.to_datetime(df['Time'], format='%H:%M').dt.hour
df['is_evening'] = (df['hour'] >= 17).astype(int)

df = df.drop(columns=['Invoice ID', 'Date', 'Time', 'City', 'Tax 5%', 'cogs', 'gross margin percentage', 'gross income'])
df = pd.get_dummies(df, columns=['Product line', 'Branch', 'Customer type', 'Gender', 'Payment'])

df.to_csv('data/features.csv', index=False)

numeric = df.select_dtypes(include=[np.number])
corr = numeric.corr()['Total'].drop('Total').sort_values(ascending=False)
print("\nTop correlations with Total Sales:")
print(corr.head(10))

plt.figure(figsize=(10, 6))
corr.head(15).plot(kind='bar', color='steelblue')
plt.title('Feature Correlation with Total Sales')
plt.tight_layout()
plt.savefig('data/correlation.png')
print("\nCorrelation chart saved to data/correlation.png")


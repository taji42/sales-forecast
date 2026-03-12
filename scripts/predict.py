import pandas as pd
import joblib

rf = joblib.load('models/rf_model.pkl')
feature_names = joblib.load('models/feature_names.pkl')

date_input = input("Enter a date (YYYY-MM-DD): ")
category_input = input("Enter product category:\n  1. Health and beauty\n  2. Electronic accessories\n  3. Home and lifestyle\n  4. Sports and travel\n  5. Food and beverages\n  6. Fashion accessories\nYour choice: ")

categories = {
    '1': 'Health and beauty',
    '2': 'Electronic accessories',
    '3': 'Home and lifestyle',
    '4': 'Sports and travel',
    '5': 'Food and beverages',
    '6': 'Fashion accessories'
}

date = pd.to_datetime(date_input)
category = categories.get(category_input, 'Health and beauty')

features = {name: 0 for name in feature_names}
features['month'] = date.month
features['day_of_week'] = date.dayofweek
features['is_weekend'] = 1 if date.dayofweek in [5, 6] else 0
features['hour'] = 14
features['is_evening'] = 0
features['Unit price'] = 55.0
features['Quantity'] = 5
features['Rating'] = 7.0

col_name = f'Product line_{category}'
if col_name in features:
    features[col_name] = 1

features['Branch_A'] = 1
features['Customer type_Member'] = 1
features['Gender_Female'] = 1
features['Payment_Ewallet'] = 1

X = pd.DataFrame([features])
prediction = rf.predict(X)[0]

print(f"\nDate: {date.strftime('%A, %B %d %Y')}")
print(f"Category: {category}")
print(f"Weekend: {'Yes' if features['is_weekend'] else 'No'}")
print(f"\nPredicted Total Sale: ${prediction:.2f}")

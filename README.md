# Supermarket Sales Forecasting 🚀

A machine learning project that predicts transaction totals based on historical consumer patterns using a Random Forest Regressor.

## 📊 Project Overview
This project moves beyond descriptive analytics to **predictive modeling**. By analyzing features like product category, time of day, and day of week, the model provides a reliable estimate of future sale amounts.

Built as a progression from [Project 1: Supermarket Sales Data Pipeline](https://github.com/YOUR_USERNAME/YOUR_PROJECT1_REPO) — where I asked *"what happened?"* — this project asks *"what will happen next?"*

## 🛠️ Technical Stack
- **Languages:** Python (v3.12)
- **ML Frameworks:** Scikit-learn (Random Forest, Linear Regression)
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Serialization:** Joblib (model persistence)

## 🏗️ The Engineering Pipeline
1. **Feature Engineering:** Extracted temporal features (month, day of week, is_weekend, hour, is_evening) from raw timestamps.
2. **One-Hot Encoding:** Categorical variables (Branch, Product Line, Payment, Gender) encoded into binary vectors.
3. **Data Leakage Removal:** Dropped Tax 5%, COGS, and gross income — columns mathematically derived from Total — so the model learns real patterns, not arithmetic.
4. **Model Comparison:** Trained both Linear Regression (MAE: $59.98) and Random Forest (MAE: $7.17). Random Forest won decisively.
5. **Deployment:** A script that takes a future date + product category and returns a predicted sale amount.

## 📁 Project Structure
```
sales_forecast/
├── data/
│   ├── sales.csv               # Raw dataset
│   ├── features.csv            # Engineered features
│   ├── correlation.png         # Feature correlation chart
│   └── predictions_chart.png  # Predicted vs actual chart
├── models/
│   ├── rf_model.pkl            # Trained Random Forest model
│   └── feature_names.pkl      # Feature columns list
├── scripts/
│   ├── prepare_data.py         # Feature engineering + correlation
│   ├── train_model.py          # Model training + evaluation
│   └── predict.py             # Deployment prediction script
└── README.md
```

## 🚀 Usage

**Step 1 — Set up environment:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

**Step 2 — Prepare data and train:**
```bash
python scripts/prepare_data.py
python scripts/train_model.py
```

**Step 3 — Run a prediction:**
```bash
python scripts/predict.py
```

Enter any future date and product category to get a predicted sale amount.

## 📈 Results

| Model | MAE |
|---|---|
| Linear Regression | $59.98 |
| Random Forest | $7.17 |

Random Forest outperformed Linear Regression by 88% — evidence that sales patterns are non-linear.

## 💡 Key Lessons
- **Data Leakage is invisible until you look:** A $0.00 MAE is a red flag, not a win.
- **Feature correlation guides model trust:** Quantity (0.71) and Unit Price (0.63) were the real predictors — not time of day.
- **Model comparison matters:** Never deploy the first model you train. Always benchmark.

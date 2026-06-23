# 🚚 Food Delivery Time Prediction

A machine learning regression project that predicts food delivery time (in minutes) based on courier attributes, order details, and geospatial distance — with a full feature engineering and modeling pipeline.

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)](https://www.kaggle.com/malekrafat)

---

## 📌 Problem Statement

Accurate delivery time prediction is a core component of any food delivery platform. This project builds a regression model that estimates how long a delivery will take based on:
- Delivery person attributes (age, ratings, vehicle type)
- Order metadata (type of food ordered)
- Geospatial data (restaurant and customer coordinates)
- Operational context (city, delivery zone)

---

## 📁 Dataset

| Property | Value |
|---|---|
| File | `deliverytime.csv` |
| Target | `Time_taken(min)` |
| Missing values | None |
| Key columns | `Delivery_person_ID`, `Restaurant_latitude/longitude`, `Delivery_location_latitude/longitude`, `Type_of_order`, `Type_of_vehicle`, `Delivery_person_Age`, `Delivery_person_Ratings` |

---

## ⚙️ Feature Engineering

### Haversine Distance
Raw GPS coordinates are converted into a single `Distance_km` feature using the **Haversine formula**, which computes the great-circle distance between the restaurant and the customer.

### ID Decomposition
The `Delivery_person_ID` column encodes structured information:
- `city_code` — the city of the restaurant
- `branch_num` — the restaurant branch number
- `Delivery_zone` — the delivery area within the city

### Encoding Strategy
| Feature | Method | Reason |
|---|---|---|
| `Type_of_order` | One-Hot Encoding | Low cardinality, nominal |
| `Type_of_vehicle` | One-Hot Encoding | Low cardinality, nominal |
| `Delivery_zone` | One-Hot Encoding | Few unique values |
| `city_code` | Target Encoding | High cardinality — avoids dimensionality explosion |

---

## 🤖 Models Trained

| Model | Type |
|---|---|
| Linear Regression | Linear baseline |
| Lasso | L1-regularized linear |
| Ridge | L2-regularized linear |
| Decision Tree | Non-linear, tree-based |
| K-Nearest Neighbors | Instance-based |
| Random Forest | Bagging ensemble |
| Gradient Boosting | Sequential ensemble |
| **XGBoost** ✅ | Optimized boosting (best model) |

---

## 📊 Results

The best-performing model is **XGBoost**, tuned via `RandomizedSearchCV` (20 iterations, 5-fold CV).

| Metric | Value |
|---|---|
| R² | *(see notebook)* |
| RMSE | *(see notebook)* |

---

## 🛠️ Tech Stack

- Python 3
- pandas, numpy, scipy
- matplotlib, seaborn, plotly
- scikit-learn
- xgboost
- haversine

---

## 📂 Project Structure

```
├── deliverytime.csv       # Raw dataset
├── notebook.ipynb         # Full pipeline: EDA → Feature Engineering → Modeling
└── README.md
```

---

## 🚀 How to Run

```bash
pip install pandas numpy scikit-learn xgboost haversine matplotlib seaborn plotly
jupyter notebook notebook.ipynb
```

---

## 👤 Author

**Malek Rafat**
- 📧 malekrafat111@gmail.com
- 🏆 Kaggle: [kaggle.com/malekrafat](https://www.kaggle.com/malekrafat)

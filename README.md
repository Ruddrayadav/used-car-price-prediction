# Used Car Price Prediction

An end-to-end machine-learning project that estimates the selling price of used cars using the CarDekho dataset. The project compares linear regression with polynomial feature expansion and Ridge regularization, then saves trained pipelines for single-car inference.

## Results at a glance

| Model | Holdout R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Linear Regression with Polynomial Features | 0.924 | ₹1,28,570.57 | ₹2,34,154.63 |
| Ridge Regression (`alpha=0.01`) | 0.924 | ₹1,28,976.00 | ₹2,35,032.60 |

R² measures how much variation in used-car price the model explains; values closer to 1 are better. MAE and RMSE report prediction error in Indian rupees, where lower values are better.

## Project structure

```text
used-car-prediction/
├── dataset/
│   └── cardekho_dataset.csv
├── Notebooks/
│   ├── 1.0_EDA.ipynb
│   ├── 2.0_Linear_Regression.ipynb
│   ├── 3.0_Polynomial_Regression.ipynb
│   ├── 4.0_Ridge_Regression.ipynb
│   ├── car_price_linear.pkl
│   ├── car_price_polynomial.pkl
│   └── car_price_ridge.pkl
└── README.md
```

## Notebook guide

| Notebook | Purpose |
| --- | --- |
| `1.0_EDA.ipynb` | Explore the dataset and understand the features. |
| `2.0_Linear_Regression.ipynb` | Train a `LinearRegression` estimator using degree-2 polynomial numerical features. |
| `3.0_Polynomial_Regression.ipynb` | Explain polynomial regression: `PolynomialFeatures` creates nonlinear input terms, then `LinearRegression` fits them. |
| `4.0_Ridge_Regression.ipynb` | Add L2 regularization and compare several Ridge `alpha` values. |

> Why do the linear and polynomial notebooks look similar? Both use degree-2 polynomial expansion. A linear estimator trained on polynomially expanded features is commonly called polynomial regression; the distinction is documented in the notebooks to make the modeling choice explicit.

## Workflow

1. Load the CarDekho data and remove likely odometer entry errors (`km_driven >= 1,000,000`).
2. Select categorical vehicle information and numerical specifications as predictors.
3. Split into training and holdout sets before preprocessing to avoid data leakage.
4. One-hot encode categorical columns and apply degree-2 polynomial expansion plus scaling to numerical columns.
5. Evaluate models with five-fold cross-validation and a final holdout test set.
6. Save each fitted pipeline with `joblib` for reuse.

## Setup

Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn joblib jupyter
```

Start Jupyter from the project folder:

```bash
jupyter notebook
```

Run the notebooks in numerical order. The paths are written assuming the notebooks are run from the `Notebooks/` directory, so the dataset is loaded from `../dataset/cardekho_dataset.csv`.

## Single-car prediction

Each trained `.pkl` file is a complete scikit-learn pipeline: it includes the preprocessing steps and model. Load one and pass a DataFrame containing the same feature columns used during training.

```python
import joblib
import pandas as pd

model = joblib.load("Notebooks/car_price_ridge.pkl")

new_car = pd.DataFrame([{
    "brand": "Maruti",
    "model": "Alto",
    "seller_type": "Individual",
    "fuel_type": "Petrol",
    "transmission_type": "Manual",
    "vehicle_age": 5,
    "km_driven": 45000,
    "mileage": 22.05,
    "engine": 796,
    "max_power": 47.3,
    "seats": 5,
}])

predicted_price = model.predict(new_car)[0]
print(f"Predicted price: ₹{predicted_price:,.0f}")
```

## Limitations and next steps

- The dataset may not represent every vehicle segment or regional pricing pattern.
- Polynomial features can create unrealistic negative predictions for some unusual cars.
- Future improvements could include log-transforming price, treating outliers more systematically, tuning hyperparameters with `GridSearchCV`, and comparing tree-based models such as Random Forest or XGBoost.

## Author

Built as a hands-on machine-learning learning project using the CarDekho used-car dataset.

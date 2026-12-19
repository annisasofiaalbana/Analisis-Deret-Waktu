# Hybrid SARIMAX-ANN: Domestic Passenger Forecasting at Juanda International Airport

## 1. Project Overview

This project is part of the Final Project for Time Series Analysis (Analisis Deret Waktu). It implements and evaluates a Hybrid SARIMAX-ANN model to forecast monthly domestic passenger traffic at Juanda International Airport, Surabaya.

The dataset covers monthly observations from January 2017 to October 2026.

## 2. Project Objectives

- Analyze the characteristics and patterns of domestic passenger traffic.
- Develop a SARIMAX model for time series forecasting.
- Apply Artificial Neural Network (ANN) to model SARIMAX residuals.
- Construct a Hybrid SARIMAX-ANN forecasting model.
- Compare forecasting performance between SARIMAX and Hybrid SARIMAX-ANN.

## 3. Dataset Description

| Attribute | Description |
|---|---|
| Object | Domestic airline passengers |
| Location | Juanda International Airport, Surabaya |
| Period | January 2017 – October 2026 |
| Frequency | Monthly |
| Target variable | Total passengers |
| Exogenous variables | Lebaran, Before Lebaran, COVID-19 |
| Data source | Statistics Indonesia (BPS) |

The target variable is transformed using the natural logarithm, while the exogenous variables are used as additional predictors in the SARIMAX model.

## 4. Methodology

The project consists of the following stages:

1. Data preparation and transformation.
2. SARIMAX modeling.
3. Residual extraction and preparation.
4. ANN training using SARIMAX residuals.
5. Residual forecasting using ANN.
6. Hybrid SARIMAX-ANN construction.
7. Model evaluation and comparison.

## 5. Python Implementation

### 5.1. Import Libraries

The following libraries are used for data processing, visualization, statistical modeling, and machine learning.

```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
```

### 5.2. Data Preparation

The dataset is loaded, the monthly date column is converted into a datetime index, and the target variable is transformed using the natural logarithm.

```python
df = pd.read_csv(
    "/content/penumpang_domestik_juanda_2017_2026.csv"
)

df["bulan"] = pd.to_datetime(df["bulan"])
df = df.set_index("bulan").asfreq("MS")

# Dependent variable
y = np.log(df["total"].astype(float))

# Exogenous variables
X = df[
    ["lebaran", "sebelum_lebaran", "covid"]
].astype(float)
```

### 5.3. SARIMAX Model Configuration

The SARIMAX model uses the following parameters:

```python
ORDER = (1, 1, 1)
SEASONAL_ORDER = (0, 1, 1, 12)

WINDOW = 6
```

The model is fitted using the training data and exogenous variables.

```python
def fit_sarimax(y_train, X_train):

    model = SARIMAX(
        y_train,
        exog=X_train,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    result = model.fit(
        disp=False,
        maxiter=500
    )

    return result
```

### 5.4. Residual Preparation

Residuals obtained from the SARIMAX model are prepared as supervised learning data using a sliding window of six previous residual values.

```python
def prepare_residual_data(model):

    burn = ORDER[1] + SEASONAL_ORDER[1] * SEASONAL_ORDER[3]

    residual = pd.Series(model.resid).iloc[burn:].dropna()
    values = residual.values

    X_res = []
    y_res = []

    for i in range(WINDOW, len(values)):
        X_res.append(values[i-WINDOW:i])
        y_res.append(values[i])

    return np.array(X_res), np.array(y_res), values
```

### 5.5. ANN Model Development

An Artificial Neural Network is developed using `MLPRegressor`. The residual input and output are standardized before model training.

```python
def train_ann(X_res, y_res):

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X_res)
    y_scaled = scaler_y.fit_transform(
        y_res.reshape(-1, 1)
    ).ravel()

    ann = MLPRegressor(
        hidden_layer_sizes=(4,),
        activation="tanh",
        solver="lbfgs",
        alpha=1.0,
        max_iter=2000,
        random_state=42
    )

    ann.fit(X_scaled, y_scaled)

    return ann, scaler_X, scaler_y
```

### 5.6. Hybrid SARIMAX-ANN Construction

The Hybrid model combines SARIMAX forecasts with ANN residual forecasts. The combination is performed on the logarithmic scale, followed by an inverse transformation to obtain predictions on the original passenger scale.

The mathematical formulation is:

**Hybrid prediction (log scale):**

`log(Y)_Hybrid = log(Y)_SARIMAX + Residual_ANN`

**Hybrid prediction (original scale):**

`Y_Hybrid = exp(log(Y)_Hybrid)`

The implementation is:

```python
pred_hybrid_log = pred_sarimax_log + pred_residual

pred_hybrid = np.exp(pred_hybrid_log)
pred_sarimax_original = np.exp(pred_sarimax_log)
```

The ANN residual forecasts are generated recursively using the previous six residual values.

### 5.7. Model Evaluation

Forecasting performance is evaluated using Mean Absolute Percentage Error (MAPE), Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE).

```python
def calculate_metrics(actual, predicted):

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(actual, predicted)

    return {
        "MAPE (%)": mape,
        "RMSE": rmse,
        "MAE": mae
    }
```

Two forecasting horizons are evaluated:

- Short-term forecasting: 12 months.
- Long-term forecasting: 36 months.

## 6. Model Evaluation Results

The evaluation results show that SARIMAX achieves lower forecasting errors than the Hybrid SARIMAX-ANN model in both testing horizons.

| Horizon | Model | MAPE (%) | RMSE | MAE |
|---|---|---:|---:|---:|
| 12 Months | SARIMAX | 10.58 | 146,849.77 | 94,084.18 |
| 12 Months | Hybrid SARIMAX-ANN | 15.10 | 198,676.94 | 131,942.61 |
| 36 Months | SARIMAX | 20.63 | 224,460.71 | 185,728.85 |
| 36 Months | Hybrid SARIMAX-ANN | 33.26 | 345,282.60 | 297,562.66 |

## 7. Conclusion

Based on the evaluation results, the SARIMAX model provides better forecasting accuracy than the Hybrid SARIMAX-ANN model for both short-term and long-term forecasting.

The ANN residual correction did not improve forecasting performance in the tested configuration. This indicates that the residual patterns were not captured effectively enough by the ANN model to reduce the overall forecasting errors.

## 8. Repository Structure

```text
Analisis-Deret-Waktu/
│
├── TUBES_ADW_Hybrid_SARIMAX_ANN.ipynb
├── README.md
└── data/
    └── penumpang_domestik_juanda_2017_2026.csv
```

## 9. Tools and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn

## 10. How to Run

1. Clone or download this repository.
2. Open the notebook using Google Colab or Jupyter Notebook.
3. Upload the required dataset.
4. Adjust the dataset file path if necessary.
5. Run all notebook cells sequentially.

## Author

Time Series Analysis Final Project  
Academic Year 2026/2027

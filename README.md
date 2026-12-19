# Hybrid SARIMAX-ANN: Domestic Passenger Forecasting at Juanda International Airport

## Project Overview

This project is part of the Final Project for Time Series Analysis (Analisis Deret Waktu). It implements and evaluates a Hybrid SARIMAX-ANN model to forecast monthly domestic passenger traffic at Juanda International Airport, Surabaya.

The dataset covers monthly observations from January 2017 to October 2026.

## Objectives

- Analyze the monthly pattern of domestic passenger traffic.
- Develop a SARIMAX model for time series forecasting.
- Develop an Artificial Neural Network (ANN) to model SARIMAX residuals.
- Construct a Hybrid SARIMAX-ANN model.
- Compare forecasting performance between SARIMAX and Hybrid SARIMAX-ANN.

## Dataset

- **Object:** Domestic airline passengers at Juanda International Airport.
- **Period:** January 2017 – October 2026.
- **Frequency:** Monthly.
- **Target variable:** Total domestic passengers.
- **Exogenous variables:** Lebaran, before Lebaran, and COVID-19 indicators.
- **Source:** Statistics Indonesia (BPS).

## Methodology

The project applies the following methods:

1. Data preparation and transformation.
2. SARIMAX modeling.
3. Residual extraction from SARIMAX.
4. ANN modeling using SARIMAX residuals.
5. Hybrid SARIMAX-ANN forecasting.
6. Model evaluation and comparison.

## Model Evaluation

The models are evaluated using:

- Mean Absolute Percentage Error (MAPE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

Two forecasting horizons are considered: 12 months and 36 months.

## Repository Structure

```text
Analisis-Deret-Waktu/
│
├── TUBES_ADW_Hybrid_SARIMAX_ANN.ipynb
└── README.md
```

## Tools and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn

## Results

The evaluation indicates that SARIMAX achieves lower forecasting errors than the Hybrid SARIMAX-ANN model in both testing horizons. The ANN residual correction did not improve forecasting accuracy in the configurations evaluated.

## Author

Time Series Analysis Final Project – 2026/2027

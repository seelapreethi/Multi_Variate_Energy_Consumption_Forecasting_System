# Multivariate Time Series Forecasting with Deep Learning

## 1. Project Overview
This project implements a **comprehensive, end-to-end system** for forecasting **multivariate time series data** using both **deep learning models** and **traditional machine learning baselines**. The system is designed to simulate real-world forecasting scenarios such as **energy demand prediction**, which is essential for operational planning in industries like energy, retail, and finance.

The pipeline follows modern **MLOps best practices**, including experiment tracking, hyperparameter optimization, walk-forward validation, and full containerization.


## 2. Problem Statement
Accurate time series forecasting is critical for decision-making in resource planning and operational efficiency. Traditional statistical models often struggle with non-linear and multivariate patterns. This project explores how **deep learning models (LSTM)** compare against **strong traditional baselines (XGBoost)** when applied to real-world, noisy, multivariate time series data.


## 3. Dataset
**Individual Household Electric Power Consumption Dataset**  
Source: **UCI Machine Learning Repository**

**Dataset characteristics:**
- Frequency: 1-minute data (resampled to hourly)
- Duration: ~4 years
- Type: Multivariate time series
- Target variable: `Global_active_power`
- Features include voltage, current, and sub-metering energy usage


## 4. Project Architecture
The system is structured as a modular ML pipeline:

1. Data acquisition and preprocessing  
2. Feature engineering  
3. Model training with walk-forward validation  
4. Hyperparameter optimization  
5. Model evaluation and visualization  
6. Containerized execution using Docker  


## 5. Project Structure

.
├── data/
│   ├── raw/                  # Raw dataset
│   └── processed/            # Processed & feature-engineered data
│
├── logs/
│   └── training.log          # Training logs
│
├── results/
│   ├── metrics.json          # Model performance metrics
│   ├── forecasts.csv         # Forecasted vs actual values
│   └── forecast_visualization.png
│
├── src/
│   ├── preprocess.py         # Data cleaning & resampling
│   ├── feature_engineering.py# Feature creation
│   ├── models.py             # LSTM & XGBoost models
│   ├── train.py              # Training & hyperparameter tuning
│   └── evaluate.py           # Evaluation & visualization
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md



## 6. Feature Engineering
The following features are generated to enhance model performance:

- **Calendar features**: hour of day, day of week, month  
- **Lag features**: previous values of the target variable  
- **Rolling statistics**: rolling mean and standard deviation over 24 and 168 hours  

These features help models capture temporal patterns, seasonality, and trends.



## 7. Models Implemented

### Deep Learning Model
- **LSTM (Long Short-Term Memory)**
  - Implemented using **PyTorch Lightning**
  - Captures long-range temporal dependencies
  - Trained using walk-forward validation

### Baseline Model
- **XGBoost Regressor**
  - Strong traditional baseline for tabular data
  - Serves as a comparison point against deep learning


## 8. Training Strategy
- **Walk-forward validation** is used to simulate real-world forecasting conditions
- **Optuna** is used for hyperparameter optimization
- **Weights & Biases** tracks experiments, metrics, and parameters
- Training logs are stored in `logs/training.log`



## 9. Evaluation Metrics
The models are evaluated using:

- **RMSE (Root Mean Squared Error)**
- **MAE (Mean Absolute Error)**

All metrics are saved in:

results/metrics.json


## 10. Results
The evaluation produces:
- Numerical performance metrics (`metrics.json`)
- Forecast values (`forecasts.csv`)
- Visualization comparing actual vs predicted values (`forecast_visualization.png`)

These outputs allow easy comparison between deep learning and baseline models.



## 11. How to Run the Project (Docker – Recommended)

### Step 1: Configure Environment Variables
cp .env.example .env


Edit `.env` and provide your Weights & Biases credentials if needed.


### Step 2: Run the Full Pipeline

docker-compose up --build

This command executes the complete pipeline:

1. Data preprocessing
2. Feature engineering
3. Model training
4. Model evaluation

All results are automatically saved to the `results/` directory.


## 12. Technologies Used

* Python
* Pandas, NumPy, Scikit-learn
* PyTorch & PyTorch Lightning
* XGBoost
* Optuna
* Weights & Biases
* Docker & Docker Compose


## 13. Reproducibility

* All dependencies are pinned in `requirements.txt`
* The pipeline is fully containerized
* Results can be reproduced on any system with Docker installed


## 14. Future Improvements

* Probabilistic forecasting using quantile loss
* Transformer-based time series models
* Model serving via REST API (FastAPI)
* CI/CD integration for automated testing
* Deployment on cloud platforms


## 15. Conclusion

This project demonstrates how modern deep learning techniques can be combined with traditional baselines and MLOps practices to build **robust, reproducible, and production-ready time series forecasting systems**.


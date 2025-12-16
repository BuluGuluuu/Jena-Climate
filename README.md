# Jena-Climate

Scripts for exploring and training models on the Jena Climate time-series.

## CNN 24-hour forecaster

Run `python notebooks/jena_cnn_forecast.py` to train a simple 1D CNN that
predicts the next 24 hours of temperature using the previous 30 hours of
multivariate weather data. If `data/jena_climate_2009_2016.csv` is missing, a
small synthetic dataset is generated automatically so the pipeline can run
offline.

The script:

- Resamples the dataset hourly with mean aggregation and drops empty hours.
- Splits the data chronologically into train/validation/test sets.
- Fits standard scalers on the training split for both features and target.
- Builds sliding windows (`SEQ_LENGTH=30`) to predict a 24-step horizon.
- Trains a lightweight CNN and saves a loss curve to `artifacts/cnn_loss.svg`.
- Reports RMSE for each forecast step on the test set.

Dependencies: Python 3, numpy, pandas, scikit-learn, and PyTorch.

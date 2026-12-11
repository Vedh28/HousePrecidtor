# Mumbai House Price Predictor

A Flask web app that estimates median house values from location and property features using the included Mumbai housing dataset.

## Inputs

The model uses longitude, latitude, housing age, rooms, bedrooms, population, households, median income, and ocean proximity. The dashboard compares Ridge, Decision Tree, and Random Forest regressors; Random Forest is used for predictions.

## Run locally

```bash
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask. The dashboard is served at `/`; predictions are submitted to `/predict`.

## Stack

Python, Flask, pandas, NumPy, and scikit-learn. A `render.yaml` file is included for deployment configuration.

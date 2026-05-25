# Bus Arrival Time Prediction

This project trains two models on `data/bus_dwell_times_654.csv` to predict the bus `arrival_time`.

- `train_and_save_models.py` trains and saves:
  - a regression pipeline (`models/regression_pipeline.joblib`)
  - an LSTM model (`models/lstm_model.h5`)
- `predict_arrival.py` loads the saved models and predicts arrival time from input features.

## Dataset Features

The CSV contains the following columns:
- `trip_id`
- `deviceid`
- `direction`
- `bus_stop`
- `date`
- `arrival_time`
- `departure_time`
- `dwell_time_in_seconds`

The model training uses these derived features:
- `trip_id`
- `deviceid`
- `direction`
- `bus_stop`
- `day_of_week`
- `month`
- `day_of_month`
- `day_of_year`

## Setup

1. Create or activate your Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

If needed, add `tensorflow` to your environment.

## Train and Save Models

Run the training script to build and save both models:

```bash
python train_and_save_models.py
```

This reads `data/bus_dwell_times_654.csv`, preprocesses features, trains:
- a scikit-learn `GradientBoostingRegressor` pipeline
- a TensorFlow LSTM model

The saved model files are written into `models/`.

## Predict from the Terminal

Use `predict_arrival.py` with required arguments:

```bash
python predict_arrival.py \
  --trip_id 1 \
  --deviceid 262 \
  --direction 1 \
  --bus_stop 109 \
  --date 2021-10-01 \
  --model all
```

Available `--model` values:
- `regression`
- `lstm`
- `all` (default)

Example output:

```text
Regression prediction: 13:45:07 (49507.0 seconds since midnight)
LSTM prediction: 13:38:22 (49096.0 seconds since midnight)
```

## Predict by Calling the Function Directly

You can import `predict_arrival.py` and call `predict()` directly from Python.

Example:

```python
from types import SimpleNamespace
import predict_arrival as pa

args = SimpleNamespace(
    trip_id=1,
    deviceid=262,
    direction=1,
    bus_stop=109,
    date="2021-10-01",
    model="all",
)

pa.predict(args)
```

This will load the saved models from `models/` and print predictions.

## Notes

- `train_and_save_models.py` reads the CSV and converts `arrival_time` to seconds since midnight.
- The prediction output shows a human-readable time plus the seconds-since-midnight value.
- If `models/` does not exist, run the training script first.

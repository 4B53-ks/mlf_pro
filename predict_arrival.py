import argparse
import joblib
import numpy as np
import pandas as pd
import os
import tensorflow as tf

MODEL_DIR = "models"
REGRESSION_PIPELINE_PATH = os.path.join(MODEL_DIR, "regression_pipeline.joblib")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.h5")


def load_models():
    if not os.path.exists(REGRESSION_PIPELINE_PATH) or not os.path.exists(PREPROCESSOR_PATH) or not os.path.exists(LSTM_MODEL_PATH):
        raise FileNotFoundError(
            "Saved models not found. Run train_and_save_models.py first to create the models in the models/ directory."
        )
    regression_pipeline = joblib.load(REGRESSION_PIPELINE_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
    return regression_pipeline, preprocessor, lstm_model


def build_feature_dataframe(args):
    df = pd.DataFrame(
        [
            {
                "trip_id": args.trip_id,
                "deviceid": args.deviceid,
                "direction": args.direction,
                "bus_stop": args.bus_stop,
                "date": pd.to_datetime(args.date, errors="coerce"),
            }
        ]
    )
    if pd.isna(df.loc[0, "date"]):
        raise ValueError("Invalid date format. Use YYYY-MM-DD.")
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    return df[["trip_id", "deviceid", "direction", "bus_stop", "day_of_week", "month", "day_of_month", "day_of_year"]]


def seconds_to_hhmmss(seconds: float) -> str:
    seconds = int(round(seconds)) % 86400
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def predict(args):
    regression_pipeline, preprocessor, lstm_model = load_models()
    features_df = build_feature_dataframe(args)

    predictions = []
    if args.model in ("regression", "all"):
        pred_seconds = regression_pipeline.predict(features_df)[0]
        predictions.append(("regression", pred_seconds))
    if args.model in ("lstm", "all"):
        X_lstm = preprocessor.transform(features_df).astype("float32")
        X_lstm = X_lstm.reshape(1, 1, X_lstm.shape[1])
        pred_seconds = lstm_model.predict(X_lstm, verbose=0)[0, 0]
        predictions.append(("lstm", pred_seconds))

    for model_name, pred_seconds in predictions:
        print(f"{model_name.title()} prediction: {seconds_to_hhmmss(pred_seconds)} ({pred_seconds:.1f} seconds since midnight)")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict bus arrival time using saved regression and LSTM models.")
    parser.add_argument("--trip_id", type=int, required=True, help="Trip ID")
    parser.add_argument("--deviceid", type=int, required=True, help="Device ID")
    parser.add_argument("--direction", type=int, choices=[0, 1], required=True, help="Direction (0 or 1)")
    parser.add_argument("--bus_stop", type=int, required=True, help="Bus stop ID")
    parser.add_argument("--date", type=str, required=True, help="Date in YYYY-MM-DD format")
    parser.add_argument(
        "--model",
        choices=["regression", "lstm", "all"],
        default="all",
        help="Which saved model to use for prediction",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict(args)

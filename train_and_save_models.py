import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import tensorflow
from keras import callbacks, layers, models

CSV_PATH = os.path.join("data", "bus_dwell_times_654.csv")
MODEL_DIR = "models"
REGRESSION_PIPELINE_PATH = os.path.join(MODEL_DIR, "regression_pipeline.joblib")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.h5")


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["arrival_time", "date"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["arrival_seconds"] = pd.to_timedelta(df["arrival_time"]).dt.seconds
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    return df


def build_preprocessor():
    categorical_cols = ["trip_id", "deviceid", "direction", "bus_stop"]
    numeric_cols = ["day_of_week", "month", "day_of_month", "day_of_year"]

    categorical_transformer = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_cols),
            ("num", numeric_transformer, numeric_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def build_regression_pipeline(preprocessor):
    regressor = GradientBoostingRegressor(random_state=42, n_estimators=200, learning_rate=0.1, max_depth=5)
    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


def build_lstm_model(input_shape):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64, activation="tanh"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mean_absolute_error"])
    return model


def seconds_to_string(seconds: float) -> str:
    seconds = int(round(seconds)) % 86400
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_data(CSV_PATH)
    features = ["trip_id", "deviceid", "direction", "bus_stop", "day_of_week", "month", "day_of_month", "day_of_year"]
    target = "arrival_seconds"

    X = df[features]
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()
    regression_pipeline = build_regression_pipeline(preprocessor)
    regression_pipeline.fit(X_train, y_train)

    joblib.dump(regression_pipeline, REGRESSION_PIPELINE_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Saved regression pipeline to {REGRESSION_PIPELINE_PATH}")

    y_pred = regression_pipeline.predict(X_test)
    print("Regression evaluation")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred):.2f} seconds")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} seconds")
    print(f"  Example prediction: {seconds_to_string(y_pred[0])} (actual {seconds_to_string(y_test[0])})")

    X_full = preprocessor.transform(df[features]).astype("float32")
    n_features = X_full.shape[1]
    X_lstm = X_full.reshape(-1, 1, n_features)
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = train_test_split(
        X_lstm, y, test_size=0.2, random_state=42
    )

    lstm_model = build_lstm_model(input_shape=(1, n_features))
    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    lstm_model.fit(
        X_train_lstm,
        y_train_lstm,
        validation_split=0.1,
        epochs=15,
        batch_size=256,
        callbacks=[early_stop],
        verbose=2,
    )

    test_metrics = lstm_model.evaluate(X_test_lstm, y_test_lstm, verbose=0)
    print("LSTM evaluation")
    print(f"  Loss (MSE): {test_metrics[0]:.2f}")
    print(f"  MAE: {test_metrics[1]:.2f} seconds")
    lstm_model.save(LSTM_MODEL_PATH)
    print(f"Saved LSTM model to {LSTM_MODEL_PATH}")


if __name__ == "__main__":
    train()

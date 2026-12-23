# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "tensorflow==2.22.1",
#     "scikit-learn==1.10.0",
#     "pandas==3.1.2",
# ]
# ///
"""The notebook's own Keras code, run thirty times, to set next to the PyTorch replay.

``cancer-ann run replay`` trains the 2020 network in PyTorch. This script trains it in Keras,
with the calls the notebook of 2020 made, on the same split and the same file, with thirty
seeds. If the port to PyTorch is faithful, both give the same range of results.

    uv run checks/keras_replay.py        # two minutes; writes results/keras_check.json

TensorFlow is not a dependency of the project: uv installs it for this script alone, with the
versions of ``checks/keras_replay.py.lock``. CI does not run it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

CSV = Path("legacy/2020/cancer_classification.csv")
OUT = Path("results/keras_check.json")
SEEDS = 30


def spread(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": round(float(array.mean()), 6),
        "sd": round(float(array.std(ddof=1)), 6),
        "min": round(float(array.min()), 6),
        "max": round(float(array.max()), 6),
    }


def main() -> None:
    df = pd.read_csv(CSV)
    X = df.drop("benign_0__mal_1", axis=1).to_numpy()
    y = df["benign_0__mal_1"].to_numpy()  # as the notebook used it; in fact 1 is benign here

    # The notebook, cells 22 and 24.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42
    )
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    runs = []
    for seed in range(SEEDS):
        keras.utils.set_random_seed(seed)  # the one thing the notebook did not do
        # Cells 27 to 30.
        ann = tf.keras.models.Sequential()
        ann.add(tf.keras.layers.Dense(units=30, activation="relu"))
        ann.add(tf.keras.layers.Dropout(rate=0.25))
        ann.add(tf.keras.layers.Dense(units=20, activation="relu"))
        ann.add(tf.keras.layers.Dropout(rate=0.25))
        ann.add(tf.keras.layers.Dense(units=10, activation="relu"))
        ann.add(tf.keras.layers.Dropout(rate=0.25))
        ann.add(tf.keras.layers.Dense(units=1, activation="sigmoid"))
        ann.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", verbose=0, patience=100
        )
        history = ann.fit(
            x=X_train,
            y=y_train,
            validation_data=(X_val, y_val),
            batch_size=64,
            epochs=500,
            callbacks=[early_stop],
            verbose=0,
        )
        # Cell 36.
        probability = ann.predict(X_test, verbose=0).ravel()
        predictions = (probability > 0.5).astype("int32")

        validation_loss = history.history["val_loss"]
        malignant = y_test == 0
        runs.append(
            {
                "seed": seed,
                "best_epoch": int(np.argmin(validation_loss)) + 1,
                "last_epoch": len(validation_loss),
                "wrong": int((predictions != y_test).sum()),
                "missed": int((malignant & (predictions == 1)).sum()),
                "false_alarms": int((~malignant & (predictions == 0)).sum()),
                "brier": round(float(np.mean((probability - y_test) ** 2)), 6),
            }
        )
        print(runs[-1], flush=True)

    wrong = pd.Series([run["wrong"] for run in runs])
    payload = {
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "seeds": SEEDS,
        "wrong": {
            "min": int(wrong.min()),
            "max": int(wrong.max()),
            "mean": round(float(wrong.mean()), 6),
            "counts": {
                str(key): int(value) for key, value in wrong.value_counts().sort_index().items()
            },
        },
        "missed": spread([run["missed"] for run in runs]),
        "false_alarms": spread([run["false_alarms"] for run in runs]),
        "best_epoch": spread([run["best_epoch"] for run in runs]),
        "last_epoch": spread([run["last_epoch"] for run in runs]),
        "brier": spread([run["brier"] for run in runs]),
        "runs": runs,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: between {wrong.min()} and {wrong.max()} wrong of {len(y_test)}")


if __name__ == "__main__":
    main()

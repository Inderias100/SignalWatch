# Import Path for managing file locations.
from pathlib import Path

# Import JSON for saving experimental statistics.
import json

# Import NumPy for saving numerical arrays.
import numpy as np

# Import pandas for restoring timestamps.
import pandas as pd

# Import joblib for saving trained objects.
import joblib

# Import time for measuring loading and saving speed.
import time

# Import preprocessing configurations.
from preprocessing import (
    RESAMPLE_INTERVAL,
    WINDOW_SIZE,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO
)

# Import selected telemetry channels.
from data_loader import SELECTED_CHANNELS

# Define the results directory.
RESULTS_DIR = Path(__file__).parent / "results"

# Create the results directory automatically.
RESULTS_DIR.mkdir(exist_ok=True)


# Define a function for saving JSON files.
def save_json(filename, data):

    # Construct the output file path.
    path = RESULTS_DIR / filename

    # Open the output file.
    with open(path, "w", encoding="utf-8") as file:

        # Save the data in readable JSON format.
        json.dump(data, file, indent=4)


# Define a function for saving the prepared dataset.
def save_prepared_data(data):

    # Record the starting time.
    start_time = time.perf_counter()

    # Display the current stage.
    print("\nSAVING PREPARED DATASET")

    # Save all numerical model inputs and evaluation information.
    np.savez(
        RESULTS_DIR / "prepared_data.npz",
        X_train=data["X_train"],
        X_validation=data["X_validation"],
        X_test=data["X_test"],
        y_validation=data["y_validation"],
        y_test=data["y_test"],
        validation_index=data["validation_index"].asi8,
        test_index=data["test_index"].asi8,
        test_rare_events=data["test_rare_events"],
        feature_columns=np.array(
            data["feature_columns"], dtype=str
        )
    )

    # Save the fitted feature scaler.
    joblib.dump(
        data["scaler"],
        RESULTS_DIR / "feature_scaler.joblib"
    )

    # Convert event ID sets into sorted lists.
    event_ids = {
        name: sorted(ids)
        for name, ids in data["split_event_ids"].items()
    }

    # Save unique anomaly event identifiers.
    save_json("split_event_ids.json", event_ids)

    # Prepare dataset statistics.
    statistics = {
        "dataset": "ESA Mission 1",
        "selected_channels": SELECTED_CHANNELS,
        "number_of_channels": len(SELECTED_CHANNELS),
        "resampling_interval": RESAMPLE_INTERVAL,
        "rolling_window": WINDOW_SIZE,
        "training_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "testing_ratio": TEST_RATIO,
        "number_of_features": int(data["X_train"].shape[1]),
        "feature_names": data["feature_columns"],
        "clean_training_observations": len(data["X_train"]),
        "validation_observations": len(data["X_validation"]),
        "testing_observations": len(data["X_test"]),
        "validation_anomalies": int(
            data["y_validation"].sum()
        ),
        "testing_anomalies": int(data["y_test"].sum()),
        "training_anomaly_events": len(event_ids["Training"]),
        "validation_anomaly_events": len(event_ids["Validation"]),
        "testing_anomaly_events": len(event_ids["Testing"]),
        "validation_start": str(data["validation_index"].min()),
        "validation_end": str(data["validation_index"].max()),
        "testing_start": str(data["test_index"].min()),
        "testing_end": str(data["test_index"].max())
    }

    # Save dataset statistics.
    save_json("dataset_statistics.json", statistics)

    # Calculate the saved dataset file size.
    size = (
        (RESULTS_DIR / "prepared_data.npz").stat().st_size
        / 1024**2
    )

    # Display the saved dataset size.
    print(f"Saved dataset size: {size:.2f} MiB")

    # Display the saving execution time.
    print(
        f"Saving time: "
        f"{time.perf_counter() - start_time:.2f} seconds"
    )

    # Display the results directory.
    print("Results directory:", RESULTS_DIR)


# Define a function for checking saved dataset availability.
def prepared_data_exists():

    # Define the required dataset files.
    required_files = [
        "prepared_data.npz",
        "feature_scaler.joblib",
        "dataset_statistics.json",
        "split_event_ids.json"
    ]

    # Check whether all required files exist.
    return all(
        (RESULTS_DIR / filename).exists()
        for filename in required_files
    )


# Define a function for loading the saved dataset.
def load_prepared_data():

    # Record the starting time.
    start_time = time.perf_counter()

    # Display the current stage.
    print("\nLOADING SAVED DATASET")

    # Load the saved numerical arrays.
    with np.load(
        RESULTS_DIR / "prepared_data.npz",
        allow_pickle=False
    ) as archive:

        # Restore all saved arrays.
        data = {
            key: archive[key]
            for key in archive.files
        }

    # Restore validation timestamps.
    data["validation_index"] = pd.to_datetime(
        data["validation_index"], unit="ns", utc=True
    )

    # Restore testing timestamps.
    data["test_index"] = pd.to_datetime(
        data["test_index"], unit="ns", utc=True
    )

    # Restore the feature names as a list.
    data["feature_columns"] = data["feature_columns"].tolist()

    # Load the fitted feature scaler.
    data["scaler"] = joblib.load(
        RESULTS_DIR / "feature_scaler.joblib"
    )

    # Open the saved anomaly event identifiers.
    with open(
        RESULTS_DIR / "split_event_ids.json",
        "r",
        encoding="utf-8"
    ) as file:

        # Restore event identifiers as sets.
        data["split_event_ids"] = {
            name: set(ids)
            for name, ids in json.load(file).items()
        }

    # Display the restored training dimensions.
    print("X_train:", data["X_train"].shape)

    # Display the restored validation dimensions.
    print("X_validation:", data["X_validation"].shape)

    # Display the restored testing dimensions.
    print("X_test:", data["X_test"].shape)

    # Display the loading execution time.
    print(
        f"Loading time: "
        f"{time.perf_counter() - start_time:.2f} seconds"
    )

    # Return the restored dataset.
    return data
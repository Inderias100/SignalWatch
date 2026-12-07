# Import pandas for data processing.
import pandas as pd

# Import NumPy for numerical computations.
import numpy as np

# Import garbage collection for memory management.
import gc

# Import time for measuring execution speed.
import time

# Import StandardScaler for feature standardization.
from sklearn.preprocessing import StandardScaler

# Import dataset loading functions and selected channels.
from data_loader import load_channel, load_metadata, SELECTED_CHANNELS

# Define the resampling interval.
RESAMPLE_INTERVAL = "5min"

# Define the rolling window size.
WINDOW_SIZE = 6

# Allocate 50% of observations for training.
TRAIN_RATIO = 0.50

# Allocate 15% of observations for validation.
VALIDATION_RATIO = 0.15

# Allocate the remaining 35% for testing.
TEST_RATIO = 0.35


# Define a function to prepare the multivariate dataset.
def prepare_dataset():

    # Record the starting time.
    start_time = time.perf_counter()

    # Create a list to store processed channels.
    processed_channels = []

    # Initialize the total original measurement count.
    total_measurements = 0

    # Display the preprocessing stage.
    print("\nDATA PREPROCESSING")

    # Display a separator.
    print("=" * 60)

    # Display the selected resampling interval.
    print("Resampling interval:", RESAMPLE_INTERVAL)

    # Process each selected channel individually.
    for channel_name in SELECTED_CHANNELS:

        # Display the channel being processed.
        print(f"\nProcessing {channel_name}...")

        # Load the original telemetry channel.
        data = load_channel(channel_name)

        # Record the original measurement count.
        original_count = len(data)

        # Add the count to the total measurements.
        total_measurements += original_count

        # Convert timestamps to UTC.
        data.index = pd.to_datetime(data.index, utc=True)

        # Check whether timestamps require sorting.
        if not data.index.is_monotonic_increasing:

            # Sort observations chronologically.
            data = data.sort_index()

        # Check for duplicate timestamps.
        if data.index.has_duplicates:

            # Retain the first observation at each timestamp.
            data = data[~data.index.duplicated(keep="first")]

        # Calculate the mean within each five-minute interval.
        resampled = data[channel_name].resample(
            RESAMPLE_INTERVAL
        ).mean()

        # Convert the resampled values to float32.
        resampled = resampled.astype("float32")

        # Preserve the original channel name.
        resampled.name = channel_name

        # Store the processed channel.
        processed_channels.append(resampled)

        # Display the original measurement count.
        print(f"Original measurements: {original_count:,}")

        # Display the number of resampled intervals.
        print(f"Resampled intervals: {len(resampled):,}")

        # Display missing intervals.
        print(f"Missing intervals: {resampled.isna().sum():,}")

        # Calculate the percentage reduction in row count.
        reduction = (1 - len(resampled) / original_count) * 100

        # Display the percentage reduction.
        print(f"Size reduction: {reduction:.2f}%")

        # Delete the original large DataFrame.
        del data

        # Release unused memory.
        gc.collect()

    # Combine all selected channels using their timestamps.
    dataset = pd.concat(processed_channels, axis=1)

    # Sort the combined dataset chronologically.
    dataset = dataset.sort_index()

    # Display the combined dataset stage.
    print("\nCOMBINED DATASET")

    # Display a separator.
    print("=" * 60)

    # Display total original measurements.
    print(f"Total original measurements: {total_measurements:,}")

    # Display the number of aligned observations.
    print(f"Total aligned rows: {len(dataset):,}")

    # Display the number of telemetry features.
    print("Total features:", dataset.shape[1])

    # Display the dataset dimensions.
    print("Dataset shape:", dataset.shape)

    # Display the starting timestamp.
    print("Start date:", dataset.index.min())

    # Display the ending timestamp.
    print("End date:", dataset.index.max())

    # Display the missing value statistics.
    print("\nMissing values per channel:")

    # Count missing values in each channel.
    print(dataset.isna().sum())

    # Count rows containing at least one missing value.
    missing_rows = dataset.isna().any(axis=1).sum()

    # Display the total number of incomplete rows.
    print(f"\nIncomplete rows: {missing_rows:,}")

    # Display the first five aligned observations.
    print("\nFirst five observations:")

    # Print the first five rows.
    print(dataset.head())

    # Calculate memory usage in MiB.
    memory = dataset.memory_usage(deep=True).sum() / 1024**2

    # Display the combined dataset memory usage.
    print(f"\nMemory usage: {memory:.2f} MiB")

    # Calculate preprocessing execution time.
    elapsed_time = time.perf_counter() - start_time

    # Display preprocessing execution time.
    print(f"Preprocessing time: {elapsed_time:.2f} seconds")

    # Return the combined multivariate dataset.
    return dataset


# Define a function to assign official ESA event labels.
def label_dataset(dataset, labels, anomaly_types):

    # Display the current processing stage.
    print("\nANOMALY LABELING")

    # Select annotations associated with our selected channels.
    events = labels[
        labels["Channel"].isin(SELECTED_CHANNELS)
    ].merge(anomaly_types, on="ID", how="left")

    # Convert annotation starting times to UTC.
    events["StartTime"] = pd.to_datetime(
        events["StartTime"], utc=True, format="mixed"
    )

    # Convert annotation ending times to UTC.
    events["EndTime"] = pd.to_datetime(
        events["EndTime"], utc=True, format="mixed"
    )

    # Initialize all observations as normal.
    dataset["label"] = np.zeros(len(dataset), dtype=np.int8)

    # Initialize rare normal event indicators.
    dataset["rare_event"] = np.zeros(len(dataset), dtype=np.int8)

    # Initialize communication gap indicators.
    dataset["communication_gap"] = np.zeros(
        len(dataset), dtype=np.int8
    )

    # Define the duration of each resampled interval.
    interval = pd.Timedelta(RESAMPLE_INTERVAL)

    # Process each official event annotation.
    for event in events.itertuples(index=False):

        # Locate the first overlapping resampled interval.
        left = dataset.index.searchsorted(
            event.StartTime - interval, side="right"
        )

        # Locate the end of the annotated event.
        right = dataset.index.searchsorted(
            event.EndTime, side="right"
        )

        # Check whether the event is a genuine anomaly.
        if event.Category == "Anomaly":

            # Assign anomaly labels to overlapping observations.
            dataset.iloc[
                left:right, dataset.columns.get_loc("label")
            ] = 1

        # Check whether the event is rare but normal.
        elif event.Category == "Rare Event":

            # Mark rare normal event observations.
            dataset.iloc[
                left:right, dataset.columns.get_loc("rare_event")
            ] = 1

        # Check whether the event is a communication gap.
        elif event.Category == "Communication Gap":

            # Mark communication gap observations.
            dataset.iloc[
                left:right,
                dataset.columns.get_loc("communication_gap")
            ] = 1

    # Display the number of anomalous observations.
    print("Anomalous observations:", int(dataset["label"].sum()))

    # Display the number of rare-event observations.
    print("Rare-event observations:", int(dataset["rare_event"].sum()))

    # Display the number of communication gap observations.
    print(
        "Communication gap observations:",
        int(dataset["communication_gap"].sum())
    )

    # Return the labeled dataset.
    return dataset


# Define a function to generate temporal features.
def engineer_features(dataset):

    # Display the current processing stage.
    print("\nTEMPORAL FEATURE ENGINEERING")

    # Create a DataFrame for engineered features.
    features = pd.DataFrame(index=dataset.index)

    # Select the original telemetry measurements.
    telemetry = dataset[SELECTED_CHANNELS].copy()

    # Mark communication gaps as missing measurements.
    telemetry.loc[dataset["communication_gap"] == 1] = np.nan

    # Calculate the sampling interval in minutes.
    interval_minutes = (
        pd.Timedelta(RESAMPLE_INTERVAL).total_seconds() / 60
    )

    # Process each selected telemetry channel.
    for channel in SELECTED_CHANNELS:

        # Obtain the original channel measurements.
        values = telemetry[channel]

        # Preserve the original telemetry value.
        features[channel] = values

        # Calculate the rolling mean.
        features[f"{channel}_mean"] = values.rolling(
            WINDOW_SIZE
        ).mean()

        # Calculate the rolling standard deviation.
        features[f"{channel}_std"] = values.rolling(
            WINDOW_SIZE
        ).std()

        # Calculate the rate of change per minute.
        features[f"{channel}_rate"] = values.diff() / interval_minutes

    # Convert numerical features to float32.
    features = features.astype("float32")

    # Replace infinite values with missing values.
    features.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Attach official anomaly labels.
    features["label"] = dataset["label"]

    # Attach rare normal event indicators.
    features["rare_event"] = dataset["rare_event"]

    # Record the number of observations before cleaning.
    original_rows = len(features)

    # Remove incomplete feature observations.
    features = features.dropna()

    # Display the rolling window size.
    print("Rolling window:", WINDOW_SIZE)

    # Display the rolling window duration.
    print("Window duration:", WINDOW_SIZE * interval_minutes, "minutes")

    # Display the number of machine learning features.
    print("Total ML features:", features.shape[1] - 2)

    # Display the number of removed observations.
    print("Removed rows:", original_rows - len(features))

    # Display the final number of observations.
    print("Final observations:", len(features))

    # Display the final dataset dimensions.
    print("Final dataset shape:", features.shape)

    # Display the number of retained anomalous observations.
    print("Retained anomalies:", int(features["label"].sum()))

    # Return the engineered dataset.
    return features


# Define a function to obtain genuine anomaly annotations.
def get_anomaly_events():

    # Load the official dataset metadata.
    _, labels, anomaly_types = load_metadata()

    # Select annotations associated with our selected channels.
    events = labels[
        labels["Channel"].isin(SELECTED_CHANNELS)
    ].merge(anomaly_types, on="ID", how="left")

    # Retain only genuine anomaly annotations.
    events = events[events["Category"] == "Anomaly"].copy()

    # Convert event starting times to UTC.
    events["StartTime"] = pd.to_datetime(
        events["StartTime"], utc=True, format="mixed"
    )

    # Convert event ending times to UTC.
    events["EndTime"] = pd.to_datetime(
        events["EndTime"], utc=True, format="mixed"
    )

    # Return genuine anomaly annotations.
    return events


# Define a function to identify retained anomaly events.
def get_split_event_ids(subset, events):

    # Create a set for storing unique anomaly IDs.
    event_ids = set()

    # Define the duration of each resampled interval.
    interval = pd.Timedelta(RESAMPLE_INTERVAL)

    # Obtain timestamps of retained anomalous observations.
    anomaly_index = subset.index[subset["label"] == 1]

    # Process each genuine anomaly annotation.
    for event in events.itertuples(index=False):

        # Locate the first potentially overlapping observation.
        left = anomaly_index.searchsorted(
            event.StartTime - interval, side="right"
        )

        # Locate the last potentially overlapping observation.
        right = anomaly_index.searchsorted(
            event.EndTime, side="right"
        )

        # Check whether the event has retained observations.
        if right > left:

            # Store the unique event identifier.
            event_ids.add(event.ID)

    # Return the unique retained anomaly event IDs.
    return event_ids


# Define a function to split and standardize the dataset.
def split_dataset(dataset):

    # Display the current processing stage.
    print("\nCHRONOLOGICAL DATA SPLITTING")

    # Display the training proportion.
    print(f"Training ratio: {TRAIN_RATIO * 100:.0f}%")

    # Display the validation proportion.
    print(f"Validation ratio: {VALIDATION_RATIO * 100:.0f}%")

    # Display the testing proportion.
    print(f"Testing ratio: {TEST_RATIO * 100:.0f}%")

    # Calculate the training split position.
    train_end = int(len(dataset) * TRAIN_RATIO)

    # Calculate the validation split position.
    validation_end = int(
        len(dataset) * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    # Select the earliest observations for training.
    train = dataset.iloc[:train_end]

    # Select the following observations for validation.
    validation = dataset.iloc[train_end:validation_end]

    # Select the latest observations for testing.
    test = dataset.iloc[validation_end:]

    # Identify actual machine learning feature columns.
    feature_columns = [
        column for column in dataset.columns
        if column not in ["label", "rare_event"]
    ]

    # Load genuine anomaly annotations once.
    events = get_anomaly_events()

    # Create a dictionary for anomaly event IDs in each split.
    split_event_ids = {}

    # Process each chronological dataset split.
    for name, subset in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test)
    ]:

        # Display the dataset split name.
        print(f"\n{name} dataset:")

        # Display the total number of observations.
        print("Total observations:", len(subset))

        # Display the number of normal observations.
        print(
            "Normal observations:",
            int((subset["label"] == 0).sum())
        )

        # Display the number of anomalous observations.
        print("Anomalous observations:", int(subset["label"].sum()))

        # Display the percentage of anomalous observations.
        print(
            f"Anomaly percentage: "
            f"{subset['label'].mean() * 100:.4f}%"
        )

        # Display the starting timestamp.
        print("Start date:", subset.index.min())

        # Display the ending timestamp.
        print("End date:", subset.index.max())

        # Identify unique anomaly events with retained observations.
        event_ids = get_split_event_ids(subset, events)

        # Store the event IDs for overlap checking.
        split_event_ids[name] = event_ids

        # Display the number of unique retained anomaly events.
        print("Unique anomaly events:", len(event_ids))

        # Display the unique anomaly event identifiers.
        print("Anomaly event IDs:", sorted(event_ids))

        # Count rare-event observations that are not anomalies.
        rare_normal_count = (
            (subset["rare_event"] == 1) &
            (subset["label"] == 0)
        ).sum()

        # Display the number of rare normal observations.
        print("Rare normal observations:", int(rare_normal_count))

    # Display the event overlap checking stage.
    print("\nANOMALY EVENT OVERLAP CHECK")

    # Identify events shared between training and validation.
    train_validation_overlap = (
        split_event_ids["Training"] &
        split_event_ids["Validation"]
    )

    # Identify events shared between validation and testing.
    validation_test_overlap = (
        split_event_ids["Validation"] &
        split_event_ids["Testing"]
    )

    # Identify events shared between training and testing.
    train_test_overlap = (
        split_event_ids["Training"] &
        split_event_ids["Testing"]
    )

    # Display training and validation event overlap.
    print(
        "Training-validation shared events:",
        sorted(train_validation_overlap)
    )

    # Display validation and testing event overlap.
    print(
        "Validation-testing shared events:",
        sorted(validation_test_overlap)
    )

    # Display training and testing event overlap.
    print(
        "Training-testing shared events:",
        sorted(train_test_overlap)
    )

    # Calculate the duration of the preceding feature window.
    window_duration = pd.Timedelta(RESAMPLE_INTERVAL) * (WINDOW_SIZE - 1)

    # Obtain timestamps of anomalous training observations.
    anomaly_times = train.index[train["label"] == 1]

    # Find anomalies occurring before or at each training timestamp.
    right = anomaly_times.searchsorted(train.index, side="right")

    # Find anomalies occurring within each preceding feature window.
    left = anomaly_times.searchsorted(
        train.index - window_duration, side="left"
    )

    # Retain observations whose feature windows contain no known anomalies.
    normal_train = train[(right == left) & (train["label"] == 0)]

    # Display additional observations excluded due to contaminated windows.
    print(
        "Additional contaminated training windows excluded:",
        int((train["label"] == 0).sum()) - len(normal_train)
    )

    # Initialize the feature standardization algorithm.
    scaler = StandardScaler()

    # Fit the scaler using normal training observations only.
    X_train = scaler.fit_transform(
        normal_train[feature_columns]
    ).astype("float32")

    # Standardize validation features using training statistics.
    X_validation = scaler.transform(
        validation[feature_columns]
    ).astype("float32")

    # Standardize testing features using training statistics.
    X_test = scaler.transform(
        test[feature_columns]
    ).astype("float32")

    # Extract validation ground-truth labels.
    y_validation = validation["label"].to_numpy()

    # Extract testing ground-truth labels.
    y_test = test["label"].to_numpy()

    # Display the final model input stage.
    print("\nFINAL MODEL INPUTS")

    # Display normal training dataset dimensions.
    print("X_train:", X_train.shape)

    # Display validation dataset dimensions.
    print("X_validation:", X_validation.shape)

    # Display testing dataset dimensions.
    print("X_test:", X_test.shape)

    # Display the number of training anomalies excluded.
    print(
        "Training anomalies excluded:",
        len(train) - len(normal_train)
    )

    # Return model inputs and evaluation information.
    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_validation": y_validation,
        "y_test": y_test,
        "validation_index": validation.index,
        "test_index": test.index,
        "test_rare_events": test["rare_event"].to_numpy(),
        "feature_columns": feature_columns,
        "scaler": scaler,
        "split_event_ids": split_event_ids
    }
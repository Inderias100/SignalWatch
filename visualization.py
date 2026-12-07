# Import numerical computation library.
import numpy as np

# Import pandas for loading experimental results.
import pandas as pd

# Import joblib for loading saved models.
import joblib

# Import matplotlib for generating figures.
import matplotlib

# Use a non-interactive backend for saving figures.
matplotlib.use("Agg")

# Import plotting functions.
import matplotlib.pyplot as plt

# Import PCA for two-dimensional cluster visualization.
from sklearn.decomposition import PCA

# Import precision-recall evaluation.
from sklearn.metrics import precision_recall_curve

# Import the saved results directory.
from storage import RESULTS_DIR


# Create a directory for all final figures.
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Define reproducible random state.
RANDOM_STATE = 42

# Define consistent model colors.
COLORS = {
    "Gaussian": "#64748b",
    "Isolation_Forest": "#d97706",
    "Global_PCA": "#9333ea",
    "SignalWatch-D": "#2563eb",
    "SignalWatch-R": "#059669",
    "SignalWatch-H": "#dc2626"
}

# Define consistent plotting settings.
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# Save a high-resolution figure.
def save_figure(fig, filename):

    # Adjust the figure layout.
    fig.tight_layout()

    # Save the figure for presentations and reports.
    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    # Release plotting memory.
    plt.close(fig)

    # Confirm successful saving.
    print(f"Saved: {filename}")


# FIGURE 1: Visualize behavioral clusters.
def plot_clusters(prepared_data):

    # Load trained SignalWatch variants.
    models = joblib.load(
        RESULTS_DIR / "signalwatch_variants.joblib"
    )

    # Select the distance-based SignalWatch model.
    model = models["SignalWatch-D"]

    # Retrieve normal training observations.
    X_train = prepared_data["X_train"]

    # Initialize reproducible random sampling.
    rng = np.random.default_rng(RANDOM_STATE)

    # Select a manageable visualization sample.
    indices = rng.choice(
        len(X_train),
        size=min(15000, len(X_train)),
        replace=False
    )

    # Retrieve sampled observations.
    sample = X_train[indices]

    # Predict behavioral cluster assignments.
    clusters = model.kmeans.predict(sample)

    # Initialize PCA for visualization only.
    projection = PCA(n_components=2)

    # Project sampled observations into two dimensions.
    reduced = projection.fit_transform(sample)

    # Project original cluster centroids.
    centroids = projection.transform(
        model.kmeans.cluster_centers_
    )

    # Create the cluster figure.
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot observations belonging to each cluster.
    for cluster_id in range(model.n_clusters):

        # Identify observations in the current cluster.
        mask = clusters == cluster_id

        # Plot the current cluster.
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            s=8,
            alpha=0.35,
            label=f"Cluster {cluster_id + 1}"
        )

    # Plot the cluster centroids.
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=180,
        color="black",
        label="Centroids"
    )

    # Calculate explained variance percentages.
    variance = projection.explained_variance_ratio_ * 100

    # Label the projected dimensions.
    ax.set_xlabel(f"Principal Component 1 ({variance[0]:.1f}%)")
    ax.set_ylabel(f"Principal Component 2 ({variance[1]:.1f}%)")

    # Add the figure title.
    ax.set_title("SignalWatch: Normal Behavioral Clusters")

    # Add the cluster legend.
    ax.legend(markerscale=2)

    # Add a light background grid.
    ax.grid(alpha=0.15)

    # Save the figure.
    save_figure(fig, "01_behavioral_clusters.png")


# FIGURE 2: Visualize hyperparameter optimization.
def plot_optimization():

    # Load all completed optimization experiments.
    experiments = pd.read_csv(
        RESULTS_DIR / "optimization_results.csv"
    )

    # Retrieve the best F1-score for each K and alpha.
    heatmap = experiments.pivot_table(
        index="n_clusters",
        columns="alpha",
        values="f1",
        aggfunc="max"
    )

    # Create the heatmap figure.
    fig, ax = plt.subplots(figsize=(9, 6))

    # Display validation F1-scores.
    image = ax.imshow(
        heatmap.values * 100,
        cmap="YlGnBu",
        aspect="auto"
    )

    # Label alpha values.
    ax.set_xticks(range(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns)

    # Label cluster counts.
    ax.set_yticks(range(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)

    # Display numerical results inside each cell.
    for i in range(len(heatmap.index)):

        for j in range(len(heatmap.columns)):

            # Retrieve the current F1-score.
            value = heatmap.iloc[i, j] * 100

            # Display the score.
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 78 else "black"
            )

    # Identify the best configuration.
    best_position = np.unravel_index(
        np.argmax(heatmap.values),
        heatmap.shape
    )

    # Highlight the best-performing cell.
    ax.add_patch(
        plt.Rectangle(
            (best_position[1] - 0.5,
             best_position[0] - 0.5),
            1,
            1,
            fill=False,
            edgecolor="red",
            linewidth=3
        )
    )

    # Label the hyperparameters.
    ax.set_xlabel("Alpha: PCA Reconstruction Weight")
    ax.set_ylabel("Number of Clusters")

    # Add the figure title.
    ax.set_title("Hyperparameter Optimization: Best Validation F1")

    # Add the color scale.
    fig.colorbar(image, ax=ax, label="F1-score (%)")

    # Save the figure.
    save_figure(fig, "02_hyperparameter_optimization.png")


# FIGURE 3: Compare validation and testing performance.
def plot_model_comparison(validation, testing):

    # Preserve a consistent model order.
    names = testing["model"].tolist()

    # Align validation and testing results.
    val = validation.set_index("model").loc[names]
    test = testing.set_index("model").loc[names]

    # Define model positions.
    positions = np.arange(len(names))

    # Create the comparison figure.
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 10)
    )

    # Define bar width.
    width = 0.35

    # Plot validation F1-scores.
    axes[0].bar(
        positions - width / 2,
        val["f1"] * 100,
        width,
        label="Validation",
        color="#94a3b8"
    )

    # Plot independent testing F1-scores.
    axes[0].bar(
        positions + width / 2,
        test["f1"] * 100,
        width,
        label="Independent Test",
        color="#2563eb"
    )

    # Display values above the bars.
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f", fontsize=9)

    # Configure the F1-score comparison.
    axes[0].set_title("Validation vs. Independent Testing")
    axes[0].set_ylabel("F1-score (%)")
    axes[0].set_ylim(0, 110)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(names, rotation=15)
    axes[0].legend()

    # Define independent testing metrics.
    metrics = [
        ("precision", "Precision", "#2563eb"),
        ("recall", "Recall", "#059669"),
        ("f1", "F1-score", "#d97706")
    ]

    # Plot precision, recall and F1-score.
    for i, (column, label, color) in enumerate(metrics):

        # Display the current metric.
        axes[1].bar(
            positions + (i - 1) * 0.25,
            test[column] * 100,
            width=0.25,
            label=label,
            color=color
        )

    # Configure the testing performance chart.
    axes[1].set_title("Independent Testing Performance")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(names, rotation=15)
    axes[1].legend()

    # Add light grids.
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)

    # Save the figure.
    save_figure(fig, "03_model_performance.png")


# FIGURE 4: Generate all six confusion matrices.
def plot_confusion_matrices(testing):

    # Create six plotting areas.
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 9)
    )

    # Evaluate each model's confusion matrix.
    for ax, (_, row) in zip(
        axes.flat,
        testing.iterrows()
    ):

        # Construct the original confusion matrix.
        matrix = np.array([
            [row["true_negatives"], row["false_positives"]],
            [row["false_negatives"], row["true_positives"]]
        ], dtype=int)

        # Normalize each actual class independently.
        normalized = matrix / np.maximum(
            matrix.sum(axis=1, keepdims=True),
            1
        )

        # Display normalized classification results.
        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        # Display counts and class percentages.
        for i in range(2):

            for j in range(2):

                # Display the current cell.
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:,}\n"
                    f"({normalized[i, j] * 100:.2f}%)",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if normalized[i, j] > 0.5
                        else "black"
                    )
                )

        # Label predicted classes.
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Anomaly"])

        # Label actual classes.
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Normal", "Anomaly"])

        # Label the matrix axes.
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        # Display the model name.
        ax.set_title(row["model"])

    # Add the overall figure title.
    fig.suptitle(
        "Independent Testing: Confusion Matrices",
        fontsize=17
    )

    # Save the figure.
    save_figure(fig, "04_confusion_matrices.png")


# FIGURE 5: Generate precision-recall curves.
def plot_precision_recall(predictions, testing):

    # Retrieve actual testing labels.
    y_test = predictions["actual_label"].to_numpy()

    # Create the precision-recall figure.
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot each model's precision-recall curve.
    for _, row in testing.iterrows():

        # Retrieve the current model name.
        name = row["model"]

        # Retrieve its saved anomaly ranking scores.
        scores = predictions[
            f"{name}_ranking_score"
        ].to_numpy()

        # Calculate precision and recall across thresholds.
        precision, recall, _ = precision_recall_curve(
            y_test,
            scores
        )

        # Plot the precision-recall curve.
        ax.plot(
            recall,
            precision,
            color=COLORS[name],
            linewidth=2,
            label=(
                f"{name} "
                f"(AP={row['average_precision']:.3f})"
            )
        )

    # Calculate the proportion of anomalous observations.
    prevalence = y_test.mean()

    # Display the random-ranking reference.
    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Random reference ({prevalence:.3f})"
    )

    # Configure the figure.
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Independent Testing: Precision-Recall Curves")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.2)

    # Save the figure.
    save_figure(fig, "05_precision_recall_curves.png")


# Select one detected event for the presentation figures.
def select_example_event(events, explanations):

    # Retrieve detected hybrid-model events.
    candidates = events[
        (events["model"] == "SignalWatch-H")
        & (events["detected"] == True)
    ].copy()

    # Verify that representative events are available.
    if candidates.empty:
        raise ValueError("No detected hybrid events available.")

    # Select the event with the largest retained anomaly count.
    selected = candidates.sort_values(
        ["anomalous_observations", "event_id"],
        ascending=[False, True]
    ).iloc[0]

    # Retrieve its official event ID.
    event_id = selected["event_id"]

    # Retrieve the corresponding hybrid explanation.
    explanation = explanations[
        (explanations["model"] == "SignalWatch-H")
        & (explanations["event_id"] == event_id)
    ].copy()

    # Verify that the explanation exists.
    if explanation.empty:
        raise ValueError("Selected event explanation unavailable.")

    # Return the selected event and its explanation.
    return selected, explanation


# FIGURE 6: Visualize an actual satellite anomaly.
def plot_anomaly_timeline(
    prepared_data,
    predictions,
    selected,
    explanation
):

    # Retrieve testing timestamps.
    timestamps = prepared_data["test_index"]

    # Retrieve the representative explanation timestamp.
    center = pd.to_datetime(
        explanation.iloc[0]["timestamp"],
        utc=True
    )

    # Define a six-hour visualization window.
    start = center - pd.Timedelta(hours=3)
    end = center + pd.Timedelta(hours=3)

    # Identify observations inside the selected window.
    mask = (timestamps >= start) & (timestamps <= end)

    # Retrieve positions of selected observations.
    positions = np.flatnonzero(mask)

    # Verify that the selected window contains observations.
    if len(positions) == 0:
        raise ValueError("Selected timeline window is empty.")

    # Retrieve the selected timestamps.
    times = timestamps[positions]

    # Retrieve the selected standardized observations.
    X = prepared_data["X_test"][positions]

    # Restore original engineered feature units.
    restored = prepared_data["scaler"].inverse_transform(X)

    # Retrieve feature names.
    features = prepared_data["feature_columns"]

    # Select the three highest-contributing channels.
    channels = explanation.sort_values("rank")[
        "channel"
    ].head(3).tolist()

    # Retrieve actual labels within the selected window.
    actual = predictions["actual_label"].to_numpy()[positions]

    # Retrieve hybrid model predictions.
    detected = predictions[
        "SignalWatch-H_prediction"
    ].to_numpy()[positions]

    # Retrieve hybrid anomaly scores.
    scores = predictions[
        "SignalWatch-H_ranking_score"
    ].to_numpy()[positions]

    # Create a three-part timeline.
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 10),
        sharex=True
    )

    # Plot the most influential telemetry channels.
    for channel in channels:

        # Retrieve all features associated with the channel.
        candidates = [
            i for i, name in enumerate(features)
            if channel in name
        ]

        # Prefer an explicitly named raw feature.
        raw_candidates = [
            i for i in candidates
            if "raw" in features[i].lower()
            or features[i] == channel
        ]

        # Verify that the raw feature can be identified.
        if not raw_candidates:
            raise ValueError(
                f"Raw feature not identified for {channel}. "
                f"Available features: {features}"
            )

        # Retrieve the raw feature index.
        index = raw_candidates[0]

        # Plot the resampled telemetry measurements.
        axes[0].plot(
            times,
            restored[:, index],
            linewidth=1.5,
            label=channel
        )

    # Label the telemetry plot.
    axes[0].set_title(
        f"Representative Detected Anomaly: {selected['event_id']}"
    )
    axes[0].set_ylabel("Telemetry Value")
    axes[0].legend()

    # Plot threshold-normalized anomaly scores.
    axes[1].plot(
        times,
        scores,
        color="#dc2626",
        linewidth=1.5,
        label="Hybrid anomaly score"
    )

    # Display the frozen decision threshold.
    axes[1].axhline(
        1,
        color="black",
        linestyle="--",
        label="Decision threshold"
    )

    # Highlight the representative explained observation.
    axes[1].axvline(
        center,
        color="#2563eb",
        linestyle=":",
        label="Explained observation"
    )

    # Label the anomaly score plot.
    axes[1].set_ylabel("Score / Threshold")
    axes[1].legend()

    # Display the actual anomaly labels.
    axes[2].step(
        times,
        actual,
        where="post",
        linewidth=2,
        label="Actual anomaly",
        color="#dc2626"
    )

    # Display predicted anomalies.
    axes[2].step(
        times,
        detected * 0.8,
        where="post",
        linewidth=1.5,
        linestyle="--",
        label="SignalWatch-H prediction",
        color="#2563eb"
    )

    # Label the prediction plot.
    axes[2].set_ylabel("Anomaly Status")
    axes[2].set_xlabel("Timestamp (UTC)")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["Normal", "Anomaly"])
    axes[2].set_ylim(-0.1, 1.2)
    axes[2].legend()

    # Highlight retained anomalous observations.
    for ax in axes:

        # Add a light background grid.
        ax.grid(alpha=0.2)

        # Shade intervals labelled anomalous.
        for timestamp in times[actual == 1]:

            ax.axvspan(
                timestamp,
                timestamp + pd.Timedelta(minutes=5),
                color="#dc2626",
                alpha=0.06,
                linewidth=0
            )

    # Format timestamp labels.
    fig.autofmt_xdate()

    # Save the figure.
    save_figure(fig, "06_real_anomaly_timeline.png")


# FIGURE 7: Explain channel contributions.
def plot_channel_explanation(explanation):

    # Sort channels by their anomaly contributions.
    explanation = explanation.sort_values(
        "contribution_percentage"
    )

    # Retrieve the event ID.
    event_id = explanation.iloc[0]["event_id"]

    # Retrieve the representative timestamp.
    timestamp = explanation.iloc[0]["timestamp"]

    # Create the channel explanation figure.
    fig, ax = plt.subplots(figsize=(10, 6))

    # Highlight the highest-contributing channel.
    colors = [
        "#dc2626" if rank == 1 else "#64748b"
        for rank in explanation["rank"]
    ]

    # Plot percentage contributions.
    bars = ax.barh(
        explanation["channel"],
        explanation["contribution_percentage"],
        color=colors
    )

    # Display exact contribution percentages.
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    # Set a readable horizontal range.
    ax.set_xlim(
        0,
        explanation["contribution_percentage"].max() * 1.25
    )

    # Label the contribution axis.
    ax.set_xlabel("Contribution to Anomaly Score (%)")

    # Display the event and timestamp.
    ax.set_title(
        f"SignalWatch-H: Channel-Level Explanation\n"
        f"Event {event_id} | {timestamp}"
    )

    # Add a light background grid.
    ax.grid(axis="x", alpha=0.2)

    # Save the figure.
    save_figure(fig, "07_channel_explainability.png")


# Generate concise presentation-ready result tables.
def save_presentation_tables(validation, testing):

    # Select validation F1-scores.
    val = validation[
        ["model", "f1"]
    ].rename(columns={"f1": "validation_f1"})

    # Combine validation and testing performance.
    comparison = testing.merge(val, on="model")

    # Calculate the change in F1-score.
    comparison["f1_change_pp"] = (
        comparison["f1"] - comparison["validation_f1"]
    ) * 100

    # Select the main presentation metrics.
    performance = comparison[[
        "model",
        "validation_f1",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "f1_change_pp"
    ]].copy()

    # Convert classification metrics into percentages.
    percentage_columns = [
        "validation_f1",
        "precision",
        "recall",
        "f1",
        "average_precision"
    ]

    # Convert every selected metric.
    performance[percentage_columns] *= 100

    # Rename columns to identify percentage units.
    performance = performance.rename(columns={
        "validation_f1": "validation_f1_percent",
        "precision": "test_precision_percent",
        "recall": "test_recall_percent",
        "f1": "test_f1_percent",
        "average_precision": "test_ap_percent"
    })

    # Save the main presentation table.
    performance.round(2).to_csv(
        RESULTS_DIR / "presentation_performance.csv",
        index=False
    )

    # Select operational anomaly detection metrics.
    operational = testing[[
        "model",
        "detected_events",
        "missed_events",
        "event_detection_rate",
        "false_positives",
        "false_negatives",
        "false_positive_rate",
        "rare_normal_false_alarms",
        "median_detection_delay_minutes",
        "inference_time_seconds"
    ]].copy()

    # Convert event detection rate into percentages.
    operational["event_detection_rate"] *= 100

    # Convert false positive rate into percentages.
    operational["false_positive_rate"] *= 100

    # Rename percentage columns.
    operational = operational.rename(columns={
        "event_detection_rate": "event_detection_percent",
        "false_positive_rate": "false_positive_percent"
    })

    # Save the operational performance table.
    operational.round(4).to_csv(
        RESULTS_DIR / "presentation_operational.csv",
        index=False
    )

    # Confirm successful table generation.
    print("Saved: presentation_performance.csv")
    print("Saved: presentation_operational.csv")


# Execute the complete visualization stage.
def generate_visualizations(prepared_data):

    # Display the visualization stage.
    print("\nSIGNALWATCH FINAL VISUALIZATIONS")
    print("=" * 60)

    # Load validation performance.
    validation = pd.read_csv(
        RESULTS_DIR / "validation_comparison.csv"
    )

    # Load independent testing performance.
    testing = pd.read_csv(
        RESULTS_DIR / "final_comparison.csv"
    )

    # Load official event evaluation results.
    events = pd.read_csv(
        RESULTS_DIR / "event_results.csv"
    )

    # Load channel explanations.
    explanations = pd.read_csv(
        RESULTS_DIR / "channel_explanations.csv"
    )

    # Load only prediction columns needed for visualization.
    columns = ["actual_label", "SignalWatch-H_prediction"]

    # Include every model's ranking scores.
    columns += [
        f"{name}_ranking_score"
        for name in testing["model"]
    ]

    # Load saved predictions efficiently.
    predictions = pd.read_csv(
        RESULTS_DIR / "test_predictions.csv.gz",
        usecols=columns
    )

    # Verify prediction and dataset alignment.
    if len(predictions) != len(prepared_data["X_test"]):
        raise ValueError("Prediction length does not match test data.")

    # Verify that actual labels match the prepared dataset.
    if not np.array_equal(
        predictions["actual_label"].to_numpy(),
        prepared_data["y_test"]
    ):
        raise ValueError("Prediction labels do not match test data.")

    # Select a representative detected hybrid anomaly.
    selected, explanation = select_example_event(
        events,
        explanations
    )

    # Display the selected event.
    print("Representative event:", selected["event_id"])

    # Generate the behavioral cluster figure.
    plot_clusters(prepared_data)

    # Generate the hyperparameter optimization figure.
    plot_optimization()

    # Generate the model comparison figure.
    plot_model_comparison(validation, testing)

    # Generate the confusion matrix figure.
    plot_confusion_matrices(testing)

    # Generate precision-recall curves.
    plot_precision_recall(predictions, testing)

    # Generate the real anomaly timeline.
    plot_anomaly_timeline(
        prepared_data,
        predictions,
        selected,
        explanation
    )

    # Generate the channel explanation figure.
    plot_channel_explanation(explanation)

    # Generate concise presentation tables.
    save_presentation_tables(validation, testing)

    # Confirm successful visualization.
    print("\nALL SEVEN FIGURES GENERATED SUCCESSFULLY")

    # Display the output directory.
    print("Figures directory:", FIGURES_DIR)

    # Confirm completion.
    print("\nSIGNALWATCH PROJECT COMPLETE")
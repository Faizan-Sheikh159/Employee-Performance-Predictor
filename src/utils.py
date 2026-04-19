import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def ensure_directories():
    folders = ["data", "models", "outputs", "images"]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)


def save_performance_distribution_chart(df, output_path="images/performance_distribution.png"):
    counts = df["performance_label"].value_counts().sort_index()
    labels = ["Low Performance", "High Performance"]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, counts.values)
    plt.title("Employee Performance Distribution")
    plt.xlabel("Performance Category")
    plt.ylabel("Number of Employees")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_confusion_matrix_plot(conf_matrix, output_path="images/confusion_matrix.png"):
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=["Low", "High"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_feature_importance_plot(feature_names, importances, output_path="images/feature_importance.png"):
    sorted_pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    sorted_features = [pair[0] for pair in sorted_pairs]
    sorted_importances = [pair[1] for pair in sorted_pairs]

    plt.figure(figsize=(10, 6))
    plt.barh(sorted_features, sorted_importances)
    plt.gca().invert_yaxis()
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
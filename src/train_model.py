import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from src.preprocess import preprocess_data
from src.utils import ensure_directories


def train_and_save_model(csv_path="data/employee_data.csv"):
    ensure_directories()

    df = pd.read_csv(csv_path)
    processed_df = preprocess_data(df)

    X = processed_df.drop(columns=["employee_id", "performance_score", "performance_label"])
    y = processed_df["performance_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    avg_confidence = y_prob.mean()
    class_report = classification_report(y_test, y_pred)

    joblib.dump(model, "models/performance_model.pkl")

    sample_predictions = X_test.copy()
    sample_predictions["actual_label"] = y_test.values
    sample_predictions["predicted_label"] = y_pred
    sample_predictions["prediction_probability"] = y_prob
    sample_predictions.to_csv("outputs/sample_predictions.csv", index=False)

    with open("outputs/metrics.txt", "w", encoding="utf-8") as file:
        file.write("Employee Performance Predictor - Model Metrics\n")
        file.write("=" * 50 + "\n\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall: {recall:.4f}\n")
        file.write(f"F1 Score: {f1:.4f}\n")
        file.write(f"Average Confidence: {avg_confidence:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(class_report)

    results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "avg_confidence": avg_confidence,
        "classification_report": class_report
    }

    return model, results
from src.data_generator import generate_employee_data
from src.train_model import train_and_save_model
from src.utils import ensure_directories


def main():
    ensure_directories()

    df = generate_employee_data(num_samples=500)
    df.to_csv("data/employee_data.csv", index=False)

    print("Synthetic dataset generated successfully.")
    print("Saved at: data/employee_data.csv")

    _, results = train_and_save_model("data/employee_data.csv")

    print("\nModel training completed successfully.")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print("\nClassification Report:")
    print(results["classification_report"])
    print("Saved model at: models/performance_model.pkl")
    print("Saved metrics at: outputs/metrics.txt")
    print("Saved sample predictions at: outputs/sample_predictions.csv")
    print("Saved graphs in: images/")


if __name__ == "__main__":
    main()
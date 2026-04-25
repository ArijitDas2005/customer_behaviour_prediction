from __future__ import annotations

from src.model_utils import load_dataset, train_best_model


def main() -> None:
    df = load_dataset()
    result = train_best_model(save_artifacts=True)
    metadata = result["metadata"]

    print("First five rows:")
    print(df.head(), end="\n\n")
    print("Missing values:")
    print(df.isnull().sum(), end="\n\n")
    print(f"Best model: {metadata['best_model']}")
    print(f"Accuracy: {metadata['accuracy']:.4f}\n")
    print("Classification Report:")
    print(metadata["classification_report"])
    print("Saved model to: models/purchase_prediction_model.joblib")
    print("Saved plots to: outputs")


if __name__ == "__main__":
    main()

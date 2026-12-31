from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "predict_flag_invoice.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURES = ["invoice_quantity", "invoice_dollars", "Freight",
            "total_item_quantity", "total_item_dollars"]


def load_model(model_path = MODEL_PATH):
    """
    Load trained classifier model.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def predict_invoice_flag(input_data):
    """
    Predict invoice flag for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted flag
    """
    input_df = pd.DataFrame(input_data)
    missing = [name for name in FEATURES if name not in input_df]
    if missing:
        raise ValueError("Missing invoice features: " + ", ".join(missing))
    scaler = joblib.load(SCALER_PATH)
    scaled = scaler.transform(input_df.loc[:, FEATURES])
    input_df["Predicted_Flag"] = load_model().predict(scaled)
    return input_df


if __name__ == "__main__":
    pass
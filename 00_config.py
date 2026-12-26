"""Central configuration for the Customer Purchase Prediction project."""

from pathlib import Path
from typing import Union


PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(filename: Union[str, Path]) -> Path:
    """Resolve a project file or directory from the project root."""
    return PROJECT_ROOT / filename


RANDOM_SEED = 42
TEST_SIZE = 0.20
K_BEST_FEATURES = 15
QUICK_RUN = False
SMOTE = True
EPOCHS = 100

DATA_DIR = project_path("data")
OUTPUT_DIR = project_path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = project_path("reports")
FIG_DIR = REPORT_DIR / "figures"

RAW_NAME = "online_shoppers_intention.csv"
CLEAN_NAME = "cleaned_customer_purchase_dataset.csv"

PREPROCESSING_CONFIG = {
    "random_seed": RANDOM_SEED,
    "test_size": TEST_SIZE,
    "smote": SMOTE,
    "k_best_features": K_BEST_FEATURES,
    "categorical_columns": [
        "month",
        "visitor_type",
        "operating_systems",
        "browser",
        "region",
        "traffic_type",
    ],
}

MODEL_CONFIG = {
    "epochs": EPOCHS,
    "hidden_dim": 16,
    "learning_rate": 0.01,
    "batch_size": 64,
}

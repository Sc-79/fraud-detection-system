import logging
from pathlib import Path
import yaml
import joblib
import pandas as pd

# লগিং কনফিগারেশন
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("PredictionService")

# ট্রেনিং ডেটাসেটের হুবহু কলাম অর্ডার
FEATURE_COLUMNS = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount"
]


class FraudPredictionService:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.model_cfg = self.config["model_training"]
        
        model_dir = Path(self.model_cfg["model_dir"])
        self.model_path = model_dir / self.model_cfg["model_name"]
        self.scaler_path = model_dir / self.model_cfg["scaler_name"]

        self.model = None
        self.scaler = None
        self._load_artifacts()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _load_artifacts(self) -> None:
        if not self.model_path.exists() or not self.scaler_path.exists():
            raise FileNotFoundError(
                "মডেল বা স্কেলার ফাইল পাওয়া যায়নি। আগে model_training.py রান করুন।"
            )
        logger.info("মডেল এবং স্কেলার মেমোরিতে লোড হচ্ছে...")
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        logger.info("আর্টিফ্যাক্ট লোড সম্পন্ন।")

    @staticmethod
    def _determine_risk_level(probability: float) -> str:
        if probability >= 0.80:
            return "HIGH"
        elif probability >= 0.40:
            return "MEDIUM"
        return "LOW"

    def predict_single(self, transaction_data: dict) -> dict:
        # ১. কলাম অর্ডার নিশ্চিত করে DataFrame তৈরি
        df = pd.DataFrame([transaction_data])[FEATURE_COLUMNS]

        # ২. Time এবং Amount স্কেলিং
        cols_to_scale = ["Time", "Amount"]
        df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])

        # ৩. প্রেডিকশন ও প্রোবাবিলিটি নির্ণয়
        fraud_prob = float(self.model.predict_proba(df)[0][1])
        is_fraud = bool(fraud_prob >= 0.50)
        risk_level = self._determine_risk_level(fraud_prob)

        return {
            "is_fraud": is_fraud,
            "fraud_probability": round(fraud_prob, 6),
            "risk_level": risk_level
        }


if __name__ == "__main__":
    # কুইক লোকাল স্যানিটি টেস্ট
    service = FraudPredictionService()
    sample_tx = {col: 0.0 for col in FEATURE_COLUMNS}
    sample_tx["Time"] = 406.0
    sample_tx["Amount"] = 120.50
    print("Sample Prediction Output:", service.predict_single(sample_tx))
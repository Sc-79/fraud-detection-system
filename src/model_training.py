import os
import logging
from pathlib import Path
import yaml
import joblib
import pandas as pd
import mlflow
import mlflow.lightgbm
from dotenv import load_dotenv
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)

# লগিং কনফিগারেশন
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ModelTraining")


class ModelTrainer:
    def __init__(self, config_path: str = "config/config.yaml"):
        load_dotenv()
        self.config = self._load_config(config_path)
        self.prep_cfg = self.config["data_preprocessing"]
        self.model_cfg = self.config["model_training"]
        self._setup_mlflow()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _setup_mlflow(self) -> None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "Fraud_Detection_Experiment")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow সেটআপ সম্পন্ন। URI: {tracking_uri}, Experiment: {experiment_name}")

    def train_and_evaluate(self) -> Path:
        processed_dir = Path(self.prep_cfg["processed_data_dir"])
        train_path = processed_dir / self.prep_cfg["train_file"]
        test_path = processed_dir / self.prep_cfg["test_file"]
        target_col = self.prep_cfg["target_column"]

        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError("প্রসেসড ডেটা ফাইল পাওয়া যায়নি। আগে data_preprocessing.py রান করুন।")

        logger.info("Train ও Test ডেটা লোড হচ্ছে...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]

        params = self.model_cfg["params"]
        model_dir = Path(self.model_cfg["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / self.model_cfg["model_name"]

        with mlflow.start_run(run_name="LightGBM_Fraud_Classifier"):
            logger.info(f"LightGBM মডেল ট্রেনিং শুরু হচ্ছে প্যারামিটারসহ: {params}")
            mlflow.log_params(params)

            model = LGBMClassifier(**params, verbose=-1)
            model.fit(X_train, y_train)

            # প্রেডিকশন ও প্রোবাবিলিটি নির্ণয়
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            # ইভ্যালুয়েশন মেট্রিকস হিসাব
            metrics = {
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
                "pr_auc": float(average_precision_score(y_test, y_prob)),
                "f1_score": float(f1_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred)),
                "recall": float(recall_score(y_test, y_pred)),
            }

            mlflow.log_metrics(metrics)
            logger.info(f"ইভ্যালুয়েশন মেট্রিকস: {metrics}")
            logger.info("\n" + classification_report(y_test, y_pred))

            # MLflow-তে মডেল লগ করা এবং লোকাল ফোল্ডারে সেভ করা
            mlflow.lightgbm.log_model(model, artifact_path="model")
            joblib.dump(model, model_path)
            logger.info(f"মডেল সফলভাবে সেভ করা হয়েছে: {model_path}")

        return model_path


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_and_evaluate()
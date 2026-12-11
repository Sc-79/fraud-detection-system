import logging
from pathlib import Path
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# লগিং কনফিগারেশন
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DataPreprocessing")


class DataPreprocessor:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.ingestion_cfg = self.config["data_ingestion"]
        self.prep_cfg = self.config["data_preprocessing"]
        self.model_cfg = self.config["model_training"]

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def run_preprocessing(self) -> tuple[Path, Path]:
        raw_path = Path(self.ingestion_cfg["raw_data_dir"]) / self.ingestion_cfg["raw_file_name"]
        processed_dir = Path(self.prep_cfg["processed_data_dir"])
        model_dir = Path(self.model_cfg["model_dir"])

        if not raw_path.exists():
            raise FileNotFoundError(f"কাঁচা ডেটা ফাইল পাওয়া যায়নি: {raw_path}")

        logger.info(f"ডেটা লোড হচ্ছে: {raw_path}")
        df = pd.read_csv(raw_path)
        initial_shape = df.shape

        # ১. ডুপ্লিকেট রিমুভ এবং মিসিং ভ্যালু ড্রপ
        df = df.drop_duplicates().dropna()
        logger.info(f"ক্লিনিং সম্পন্ন। পূর্বের শেপ: {initial_shape}, বর্তমান শেপ: {df.shape}")

        target_col = self.prep_cfg["target_column"]
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # ২. Stratified Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.prep_cfg["test_size"],
            random_state=self.prep_cfg["random_state"],
            stratify=y
        )
        logger.info(f"Train শেপ: {X_train.shape}, Test শেপ: {X_test.shape}")

        # ৩. Time এবং Amount কলামে RobustScaler প্রয়োগ (Data Leakage রোধে শুধু Train-এ fit)
        cols_to_scale = ["Time", "Amount"]
        scaler = RobustScaler()
        
        X_train = X_train.copy()
        X_test = X_test.copy()
        
        X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
        X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

        # ৪. প্রসেসড ডেটা ও Scaler সেভ করা
        processed_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        train_df = pd.concat([X_train, y_train], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)

        train_path = processed_dir / self.prep_cfg["train_file"]
        test_path = processed_dir / self.prep_cfg["test_file"]
        scaler_path = model_dir / self.model_cfg["scaler_name"]

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        joblib.dump(scaler, scaler_path)

        logger.info(f"Train ডেটা সেভ হয়েছে: {train_path}")
        logger.info(f"Test ডেটা সেভ হয়েছে: {test_path}")
        logger.info(f"Scaler সেভ হয়েছে: {scaler_path}")

        return train_path, test_path


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.run_preprocessing()
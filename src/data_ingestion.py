import os
import shutil
import logging
from pathlib import Path
import yaml
import kagglehub
from dotenv import load_dotenv

# লগিং কনফিগারেশন
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DataIngestion")


class DataIngestion:
    def __init__(self, config_path: str = "config/config.yaml"):
        load_dotenv()
        self.config = self._load_config(config_path)
        self.ingestion_config = self.config["data_ingestion"]
        self._validate_credentials()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _validate_credentials(self) -> None:
        username = os.getenv("KAGGLE_USERNAME")
        key = os.getenv("KAGGLE_KEY")
        if not username or not key or username == "your_kaggle_username":
            logger.warning(
                "KAGGLE_USERNAME বা KAGGLE_KEY সঠিকভাবে .env ফাইলে সেট করা নেই। "
                "পাবলিক ডেটাসেট হলে kagglehub অ্যানোনিমাসলি ডাউনলোডের চেষ্টা করবে।"
            )

    def fetch_and_save_data(self) -> Path:
        dataset_handle = self.ingestion_config["dataset_handle"]
        raw_dir = Path(self.ingestion_config["raw_data_dir"])
        raw_file_name = self.ingestion_config["raw_file_name"]
        destination_path = raw_dir / raw_file_name

        # যদি ফাইলটি ইতিমধ্যে ডাউনলোড করা থাকে, তবে পুনরায় ডাউনলোড এড়িয়ে যাবে
        if destination_path.exists():
            logger.info(f"ডেটাসেট ইতিমধ্যে বিদ্যমান: {destination_path}")
            return destination_path

        try:
            logger.info(f"Kaggle থেকে ডেটাসেট ডাউনলোড শুরু হচ্ছে: {dataset_handle}...")
            downloaded_dir = Path(kagglehub.dataset_download(dataset_handle))
            
            source_file = downloaded_dir / raw_file_name
            if not source_file.exists():
                raise FileNotFoundError(f"ডাউনলোড করা ফোল্ডারে {raw_file_name} পাওয়া যায়নি।")

            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, destination_path)
            logger.info(f"ডেটাসেট সফলভাবে সেভ করা হয়েছে: {destination_path}")
            return destination_path

        except Exception as e:
            logger.error(f"ডেটা ইনজেশনের সময় ত্রুটি ঘটেছে: {e}")
            raise


if __name__ == "__main__":
    ingestion = DataIngestion()
    saved_path = ingestion.fetch_and_save_data()
    print(f"Data ready at: {saved_path}")
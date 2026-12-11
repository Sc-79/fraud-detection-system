import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from api.schemas import TransactionInput, PredictionResponse
from src.prediction_service import FraudPredictionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("FraudAPI")

ml_services = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI সার্ভার চালু হচ্ছে, প্রেডিকশন সার্ভিস লোড করা হচ্ছে...")
    ml_services["predictor"] = FraudPredictionService()
    yield
    ml_services.clear()
    logger.info("সার্ভার বন্ধ হচ্ছে, রিসোর্স রিলিজ করা হয়েছে।")


app = FastAPI(
    title="Real-Time Credit Card Fraud Detection API",
    description="ইন্ডাস্ট্রি-লেভেল মডুলার ফ্রড ডিটেকশন মাইক্রোসার্ভিস",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", tags=["Monitoring"])
def health_check():
    model_loaded = "predictor" in ml_services and ml_services["predictor"].model is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_fraud(transaction: TransactionInput):
    if "predictor" not in ml_services:
        raise HTTPException(status_code=503, detail="মডেল সার্ভিস এখনো প্রস্তুত নয়।")

    start_time = time.perf_counter()
    try:
        tx_dict = transaction.model_dump()
        result = ml_services["predictor"].predict_single(tx_dict)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 3)

        return PredictionResponse(
            is_fraud=result["is_fraud"],
            fraud_probability=result["fraud_probability"],
            risk_level=result["risk_level"],
            latency_ms=latency_ms
        )
    except Exception as e:
        logger.error(f"প্রেডিকশনের সময় ত্রুটি: {e}")
        raise HTTPException(status_code=500, detail=f"ইন্টারনাল সার্ভার এরর: {str(e)}")
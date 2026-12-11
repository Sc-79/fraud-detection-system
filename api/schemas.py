from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    Time: float = Field(..., ge=0, description="প্রথম ট্রানজাকশন থেকে অতিবাহিত সেকেন্ড")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0, description="ট্রানজাকশন অ্যামাউন্ট")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time": 406.0,
                "V1": -2.312227, "V2": 1.951992, "V3": -1.609851, "V4": 3.997906,
                "V5": -0.522188, "V6": -1.426545, "V7": -2.537387, "V8": 1.391657,
                "V9": -2.770089, "V10": -2.772272, "V11": 3.202033, "V12": -2.899907,
                "V13": -0.595222, "V14": -4.289254, "V15": 0.389724, "V16": -1.140747,
                "V17": -2.830056, "V18": -0.016822, "V19": 0.416956, "V20": 0.126911,
                "V21": 0.517232, "V22": -0.035049, "V23": -0.465211, "V24": 0.320198,
                "V25": 0.044519, "V26": 0.177840, "V27": 0.261145, "V28": -0.143276,
                "Amount": 0.0
            }
        }
    }


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    latency_ms: float
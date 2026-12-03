
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# =====================================
# CUSTOMER SENTIMENT PREDICTION API
# =====================================

app = FastAPI(
    title="Customer Sentiment Analysis API",
    description="Predict customer feedback sentiment using DistilBERT"
)

# Load saved model once
MODEL_PATH = "./distilbert_sentiment"

print("Loading DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

device = torch.device("cpu")
model.to(device)
model.eval()

print("Model loaded successfully!")


# Request schema
class PredictionRequest(BaseModel):

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        if not value.strip():
            raise ValueError("Text cannot be empty")

        return value


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Customer Sentiment API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    label = model.config.id2label.get(
        prediction.item(),
        str(prediction.item())
    )

    return {
        "text": request.text,
        "label": label,
        "confidence": round(confidence.item(), 4)
    }

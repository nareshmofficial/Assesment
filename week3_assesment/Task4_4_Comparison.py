
import pandas as pd
import time
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from datasets import Dataset
from transformers import Trainer, TrainingArguments
import torch

# =====================================
# TASK 4 - MODEL COMPARISON
# =====================================

print("CREATING DATASET")

positive = [
    "I love this product",
    "Excellent quality",
    "Very happy with the purchase",
    "Amazing customer service",
    "The product works perfectly",
    "Great experience",
    "Very useful product",
    "Highly recommended",
    "Fantastic performance",
    "Worth the money"
] * 10

negative = [
    "I hate this product",
    "Very poor quality",
    "Completely disappointed",
    "Terrible customer service",
    "The product does not work",
    "Very bad experience",
    "Useless product",
    "Not recommended",
    "Poor performance",
    "Waste of money"
] * 10

texts = positive + negative
labels = [1] * len(positive) + [0] * len(negative)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# 1. TF-IDF MODEL

print("\nTRAINING TF-IDF MODEL")

start = time.time()

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_tfidf, y_train)

tfidf_training_time = time.time() - start

start = time.time()

tfidf_predictions = lr_model.predict(X_test_tfidf)

tfidf_inference_time = time.time() - start

tfidf_accuracy = accuracy_score(
    y_test, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)


# 2. DISTILBERT MODEL

print("\nLOADING SAVED DISTILBERT MODEL")

model_path = "./distilbert_sentiment"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

device = torch.device("cpu")
model.to(device)
model.eval()

test_dataset = Dataset.from_dict({
    "text": X_test,
    "labels": y_test
})

def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=128
    )

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)

from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

args = TrainingArguments(
    output_dir="./comparison_results",
    per_device_eval_batch_size=4,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=data_collator
)

start = time.time()

results = trainer.predict(test_dataset)

distilbert_inference_time = time.time() - start

distilbert_predictions = np.argmax(
    results.predictions,
    axis=1
)

distilbert_accuracy = accuracy_score(
    y_test, distilbert_predictions
)

distilbert_f1 = f1_score(
    y_test,
    distilbert_predictions,
    average="macro"
)


# 3. COMPARISON TABLE

comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro F1",
        "Training Time (seconds)",
        "Inference Time (seconds)"
    ],

    "TF-IDF": [
        tfidf_accuracy,
        tfidf_f1,
        tfidf_training_time,
        tfidf_inference_time
    ],

    "DistilBERT": [
        distilbert_accuracy,
        distilbert_f1,
        31.8,
        distilbert_inference_time
    ]
})

print("\nFINAL MODEL COMPARISON")

print(comparison.to_string(index=False))

comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nComparison saved to model_comparison.csv")
print("\nTASK 4 STEP 4 COMPLETED!")

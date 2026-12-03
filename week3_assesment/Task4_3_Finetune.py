
import pandas as pd
import numpy as np
import torch
import time
import inspect

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments
)

# =====================================
# TASK 4 - DISTILBERT FINE-TUNING
# =====================================

print("CREATING CUSTOMER FEEDBACK DATASET")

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

df = pd.DataFrame({
    "text": positive + negative,
    "label": [1] * len(positive) + [0] * len(negative)
})

print("Total Dataset:", len(df))


# 1. SPLIT DATASET

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Training Samples:", len(train_df))
print("Validation Samples:", len(val_df))


# 2. LOAD TOKENIZER

model_name = "distilbert-base-uncased"

print("\nLOADING TOKENIZER")

tokenizer = AutoTokenizer.from_pretrained(model_name)


# 3. TOKENIZATION

def tokenize_function(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=128
    )


train_dataset = Dataset.from_pandas(
    train_df.reset_index(drop=True)
)

val_dataset = Dataset.from_pandas(
    val_df.reset_index(drop=True)
)

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset = train_dataset.rename_column(
    "label", "labels"
)

val_dataset = val_dataset.rename_column(
    "label", "labels"
)


# 4. LOAD DISTILBERT MODEL

print("\nLOADING DISTILBERT MODEL")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label={0: "Negative", 1: "Positive"},
    label2id={"Negative": 0, "Positive": 1}
)


# 5. DATA COLLATOR

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# 6. EVALUATION METRICS

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


# 7. TRAINING ARGUMENTS

args_parameters = inspect.signature(
    TrainingArguments.__init__
).parameters

eval_argument = (
    "eval_strategy"
    if "eval_strategy" in args_parameters
    else "evaluation_strategy"
)

training_config = {
    "output_dir": "./results",
    "num_train_epochs": 2,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "accuracy",
    "report_to": "none",
    "dataloader_num_workers": 0
}

training_config[eval_argument] = "epoch"

training_args = TrainingArguments(**training_config)


# 8. TRAINER

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


# 9. TRAIN MODEL

print("\nSTARTING DISTILBERT TRAINING")
print("Training for 2 epochs...")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time


# 10. EVALUATION

results = trainer.evaluate()

print("\nDISTILBERT EVALUATION")

print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])

print("Training Time:", round(training_time, 2), "seconds")


# 11. SAVE MODEL

save_path = "./distilbert_sentiment"

trainer.save_model(save_path)

tokenizer.save_pretrained(save_path)

print("\nMODEL SAVED SUCCESSFULLY!")

print("Saved Location:", save_path)

print("\nTASK 4 STEP 3 COMPLETED!")

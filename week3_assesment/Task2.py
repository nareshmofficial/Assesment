
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import copy
import time

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# TASK 2: PYTORCH TRAINING PIPELINE
# ==========================================

# 1. Load Breast Cancer Dataset

print("1. LOADING DATASET")

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)


# 2. Split Dataset

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 4. Create CSV Files

train_df = pd.DataFrame(X_train, columns=data.feature_names)
train_df["target"] = y_train

val_df = pd.DataFrame(X_val, columns=data.feature_names)
val_df["target"] = y_val

train_df.to_csv("train_data.csv", index=False)
val_df.to_csv("val_data.csv", index=False)

print("\nCSV files created successfully!")


# 5. Create CsvDataset Class

class CsvDataset(Dataset):

    def __init__(self, file_path):

        self.data = pd.read_csv(file_path)

        self.X = self.data.drop("target", axis=1).values
        self.y = self.data["target"].values

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        features = torch.tensor(
            self.X[index],
            dtype=torch.float32
        )

        label = torch.tensor(
            self.y[index],
            dtype=torch.long
        )

        return features, label


# 6. Create DataLoaders

train_dataset = CsvDataset("train_data.csv")
val_dataset = CsvDataset("val_data.csv")

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

print("\nTraining samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# 7. Build MLP Model

class MLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


# Create model

model = MLP()

# Count parameters

total_params = sum(
    p.numel() for p in model.parameters()
)

print("\nTotal Parameters:", total_params)


# 8. Loss Function and Optimizer

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 9. Training Loop with Early Stopping

epochs = 40
patience = 7

best_accuracy = 0
best_model = None
counter = 0

train_losses = []
val_accuracies = []

print("\nSTARTING TRAINING")

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for features, labels in train_loader:

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(features)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    train_losses.append(avg_loss)

    # Validation

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            outputs = model(features)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = correct / total

    val_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {avg_loss:.4f} "
        f"Validation Accuracy: {accuracy:.4f}"
    )

    # Early Stopping

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = copy.deepcopy(model.state_dict())

        counter = 0

    else:

        counter += 1

    if counter >= patience:

        print("\nEarly stopping triggered!")

        break


# 10. Save Best Model

model.load_state_dict(best_model)

torch.save(
    model.state_dict(),
    "best_model.pth"
)

print("\nBest Validation Accuracy:", round(best_accuracy, 4))

print("Model saved successfully!")


# 11. Load Model into New Model

new_model = MLP()

new_model.load_state_dict(
    torch.load("best_model.pth", map_location="cpu", weights_only=True)
)

new_model.eval()


# 12. Verify Reloaded Model Accuracy

correct = 0
total = 0

with torch.no_grad():

    for features, labels in val_loader:

        outputs = new_model(features)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

reloaded_accuracy = correct / total

print("\nRELOADED MODEL ACCURACY:")
print("Original Accuracy:", best_accuracy)
print("Reloaded Accuracy:", reloaded_accuracy)

print(
    "Accuracy Identical:",
    np.isclose(best_accuracy, reloaded_accuracy)
)


# 13. Compare with Logistic Regression

print("\nLOGISTIC REGRESSION COMPARISON")

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val,
    logistic_predictions
)

print("PyTorch MLP Accuracy:", round(best_accuracy, 4))

print("Logistic Regression Accuracy:",
      round(logistic_accuracy, 4))


# 14. Final Summary

print("\nTASK 2 COMPLETED!")

print("Best Validation Accuracy:", round(best_accuracy, 4))
print("Reloaded Accuracy:", round(reloaded_accuracy, 4))
print("Logistic Regression Accuracy:", round(logistic_accuracy, 4))

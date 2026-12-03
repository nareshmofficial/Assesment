
import numpy as np
import matplotlib.pyplot as plt
import torch

# =====================================
# TASK 1: NEURAL NETWORK FUNDAMENTALS
# =====================================

# 1. XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# 2. Activation Functions

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


# 3. Loss Functions

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_prob):
    y_prob = np.clip(y_prob, 1e-9, 1 - 1e-9)

    return -np.mean(
        y_true * np.log(y_prob) +
        (1 - y_true) * np.log(1 - y_prob)
    )


# Test activation and loss functions

print("SOFTMAX:")
print(softmax(np.array([2.0, 1.0, 0.1])))

print("\nSIGMOID:")
print(sigmoid(np.array([-2, 0, 2])))

print("\nRELU:")
print(relu(np.array([-2, 0, 2])))

print("\nMSE:")
print(mse(np.array([1, 0]), np.array([0.8, 0.2])))

print("\nCROSS ENTROPY:")
print(cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))


# 4. Build 2-4-1 Neural Network

def train_network(learning_rate, epochs=5000):

    np.random.seed(42)

    # Weights and biases
    w1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))

    w2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward pass
        z1 = np.dot(X, w1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, w2) + b2
        a2 = sigmoid(z2)

        # Calculate loss
        loss = cross_entropy(y, a2)
        losses.append(loss)

        # Backpropagation
        dz2 = (a2 - y) / len(X)

        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, w2.T)
        dz1 = da1 * (z1 > 0)

        dw1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient Descent
        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1

        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2

        # Check training stability
        if not np.isfinite(loss):
            print("Training became unstable!")
            break

    # Final predictions (AFTER training)
    hidden = relu(np.dot(X, w1) + b1)
    predictions = sigmoid(np.dot(hidden, w2) + b2)

    return predictions, losses


# 5. Train with learning rate 0.5

print("\nTRAINING XOR NETWORK")

predictions, losses = train_network(0.5)

print("XOR Predictions:")
print(predictions.flatten().round(3))

print("Final Loss:")
print(losses[-1])


# 6. Learning Rate Comparison

pred_001, loss_001 = train_network(0.01)
pred_5, loss_5 = train_network(5)

print("\nLEARNING RATE COMPARISON")

print("LR 0.01 Final Loss:", loss_001[-1])
print("LR 0.5 Final Loss:", losses[-1])
print("LR 5 Final Loss:", loss_5[-1])


# 7. Plot Loss Curves

plt.figure(figsize=(10, 6))

plt.plot(losses, label="Learning Rate 0.5")
plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_5, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("XOR Neural Network Training Loss")

plt.legend()
plt.grid(True)
plt.show()


# 8. Manual Gradient Calculation

w = 1
x = 2
b = 0
t = 10

# Loss = (w*x + b - t)^2

error = w * x + b - t

dw = 2 * error * x
db = 2 * error

print("\nMANUAL GRADIENT")

print("Weight Gradient:", dw)
print("Bias Gradient:", db)


# 9. PyTorch Autograd Verification

w_torch = torch.tensor(1.0, requires_grad=True)
b_torch = torch.tensor(0.0, requires_grad=True)

x_torch = torch.tensor(2.0)
t_torch = torch.tensor(10.0)

loss_torch = (w_torch * x_torch + b_torch - t_torch) ** 2

loss_torch.backward()

print("\nPYTORCH AUTOGRAD")

print("w.grad:", w_torch.grad.item())
print("b.grad:", b_torch.grad.item())


# 10. Regularisation Explanations

print("\nREGULARISATION")

print("""
Dropout:
Dropout randomly disables some neurons during training.
It helps prevent overfitting.

Batch Normalization:
BatchNorm normalizes layer inputs during training.
It helps make training more stable.

Early Stopping:
Early stopping stops training when validation performance
does not improve.
It helps prevent overfitting.
""")

print("\nTASK 1 COMPLETED!")

import os
import platform
import random
import time
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

SEED = 42
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)


def print_versions():
    lines = [f"python=={platform.python_version()}"]
    lines += [f"{p}=={version(p)}" for p in ["numpy", "pandas", "scikit-learn", "matplotlib"]]
    with open(os.path.join(RESULTS, "versions.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ===== Task 1 =====
X, y = load_digits(return_X_y=True)
X = X / 16.0
y_onehot = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.3, stratify=y, random_state=SEED
)


# ===== Task 2 =====
class NeuralNetwork:
    def __init__(self, hidden_width):
        self.W = hidden_width
        self.params = {
            'W1': np.random.normal(0, 0.01, (64, self.W)),
            'b1': np.zeros((self.W,)),
            'W2': np.random.normal(0, 0.01, (self.W, self.W)),
            'b2': np.zeros((self.W,)),
            'W3': np.random.normal(0, 0.01, (self.W, 10)),
            'b3': np.zeros((10,))
        }
        self.cache = {}

    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_deriv(self, Z):
        return Z > 0

    def softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return expZ / np.sum(expZ, axis=1, keepdims=True)

    # ===== Task 3 =====
    def forward(self, X):
        Z1 = np.dot(X, self.params['W1']) + self.params['b1']
        A1 = self.relu(Z1)

        Z2 = np.dot(A1, self.params['W2']) + self.params['b2']
        A2 = self.relu(Z2)

        Z3 = np.dot(A2, self.params['W3']) + self.params['b3']
        A3 = self.softmax(Z3)

        self.cache = {'X': X, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2, 'Z3': Z3, 'A3': A3}
        return A3

    # ===== Task 4 =====
    def compute_loss(self, A3, y):
        m = y.shape[0]
        return -np.sum(y * np.log(A3 + 1e-12)) / m

    # ===== Task 5 =====
    def backward(self, y):
        m = y.shape[0]
        grads = {}

        dZ3 = (self.cache['A3'] - y) / m
        grads['W3'] = np.dot(self.cache['A2'].T, dZ3)
        grads['b3'] = np.sum(dZ3, axis=0)

        dA2 = np.dot(dZ3, self.params['W3'].T)
        dZ2 = dA2 * self.relu_deriv(self.cache['Z2'])
        grads['W2'] = np.dot(self.cache['A1'].T, dZ2)
        grads['b2'] = np.sum(dZ2, axis=0)

        dA1 = np.dot(dZ2, self.params['W2'].T)
        dZ1 = dA1 * self.relu_deriv(self.cache['Z1'])
        grads['W1'] = np.dot(self.cache['X'].T, dZ1)
        grads['b1'] = np.sum(dZ1, axis=0)

        return grads

    def update(self, grads, lr):
        for key in self.params:
            self.params[key] -= lr * grads[key]


def forward_check():
    for W in [16, 64]:
        nn = NeuralNetwork(W)
        out = nn.forward(X_train[:32])
        max_dev = np.abs(out.sum(axis=1) - 1).max()
        loss = nn.compute_loss(nn.forward(X_train), y_train)
        print(f"W={W}: output shape {out.shape}, max |row sum - 1| = {max_dev:.2e}, "
              f"rows sum to 1: {max_dev < 1e-6}, untrained loss = {loss:.4f} (ln 10 = {np.log(10):.4f})")


def gradient_check(nn):
    X_sample = X_train[:32]
    y_sample = y_train[:32]
    epsilon = 1e-5
    nn.forward(X_sample)
    analytic_grads = nn.backward(y_sample)

    rows, passed = [], 0
    while len(rows) < 10:
        key = random.choice(['W1', 'W2', 'W3'])
        P = nn.params[key]
        i, j = np.random.randint(0, P.shape[0]), np.random.randint(0, P.shape[1])
        if analytic_grads[key][i, j] == 0:
            continue
        orig = P[i, j]

        P[i, j] = orig + epsilon
        loss_plus = nn.compute_loss(nn.forward(X_sample), y_sample)
        P[i, j] = orig - epsilon
        loss_minus = nn.compute_loss(nn.forward(X_sample), y_sample)
        P[i, j] = orig

        num_grad = (loss_plus - loss_minus) / (2 * epsilon)
        analyt_grad = analytic_grads[key][i, j]
        rel_error = abs(num_grad - analyt_grad) / max(1e-12, abs(num_grad) + abs(analyt_grad))
        passed += rel_error < 1e-6
        rows.append({"param": f"{key}[{i},{j}]", "analytic": analyt_grad, "numerical": num_grad,
                     "rel_error": rel_error})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "gradient_check.csv"), index=False)
    print(df.to_string(index=False))
    print(f"Gradient check passed: {passed}/10 (required >= 9)")


# ===== Task 6 =====
def train_model(width, lr, epochs=50, batch_size=32):
    nn = NeuralNetwork(width)
    m = X_train.shape[0]
    loss_history = []

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        X_shuffled, y_shuffled = X_train[indices], y_train[indices]

        for i in range(0, m, batch_size):
            nn.forward(X_shuffled[i:i + batch_size])
            grads = nn.backward(y_shuffled[i:i + batch_size])
            nn.update(grads, lr)

        loss = nn.compute_loss(nn.forward(X_train), y_train)
        loss_history.append(loss)
        print(f"W={width} lr={lr} epoch {epoch + 1:2d}/{epochs}: train loss {loss:.4f}")

    preds = np.argmax(nn.forward(X_test), axis=1)
    acc = np.mean(preds == np.argmax(y_test, axis=1))
    return loss_history, acc, nn


# ===== Task 7 =====
def time_passes():
    rows = []
    for W in [16, 64]:
        nn = NeuralNetwork(W)
        X_sample, y_sample = X_train[:32], y_train[:32]
        nn.forward(X_sample)
        nn.backward(y_sample)
        fwd_times, bwd_times = [], []
        for _ in range(100):
            start = time.perf_counter()
            nn.forward(X_sample)
            fwd_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            nn.backward(y_sample)
            bwd_times.append(time.perf_counter() - start)
        rows.append({"width": W, "batch": 32, "forward_us": np.median(fwd_times) * 1e6,
                     "backward_us": np.median(bwd_times) * 1e6})
    df = pd.DataFrame(rows)
    df["backward_to_forward"] = df.backward_us / df.forward_us
    df.to_csv(os.path.join(RESULTS, "timing.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    set_seed()
    print_versions()

    print("\n=== Tasks 3-4 ===")
    forward_check()

    print("\n=== Task 6 ===")
    plt.figure(figsize=(12, 8))
    results, models = [], {}
    for W in [16, 64]:
        for lr in [0.001, 0.01, 0.1]:
            set_seed()
            losses, acc, models[(W, lr)] = train_model(W, lr)
            results.append({"width": W, "lr": lr, "final_train_loss": losses[-1], "test_accuracy": acc})
            print(f"W={W} lr={lr}: final test accuracy {acc:.4f}")
            plt.plot(range(1, 51), losses, label=f"W={W}, LR={lr}")
    pd.DataFrame(results).to_csv(os.path.join(RESULTS, "accuracy.csv"), index=False)

    plt.title("Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss (train)")
    plt.legend()
    plt.grid(alpha=.3)
    plt.savefig(os.path.join(RESULTS, "loss_curves.png"), dpi=150)

    print("\n=== Task 5 ===")
    gradient_check(models[(64, 0.1)])

    print("\n=== Task 7 ===")
    time_passes()

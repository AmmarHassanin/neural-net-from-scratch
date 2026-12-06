"""Train the NumPy MLP on the scikit-learn digits dataset (8x8 handwritten digits, bundled offline)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nn import MLP

OUT = Path(__file__).parent / "results"
SEED = 42


def main() -> None:
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=SEED)

    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

    model = MLP([64, 128, 64, 10], seed=SEED)
    history = model.fit(X_train, y_train, X_val, y_val, epochs=60, batch_size=32, lr=0.03, seed=SEED)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, pred, digits=3))

    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "test_accuracy": round(acc, 4),
                "final_val_accuracy": round(history["val_acc"][-1], 4),
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
                "architecture": [64, 128, 64, 10],
            },
            indent=2,
        )
    )

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(history["val_acc"], color="tab:green")
    ax[1].set(title="Validation accuracy", xlabel="epoch", ylim=(0.8, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=120)

    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set(title="Confusion matrix (test set)", xlabel="predicted", ylabel="true", xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=120)


if __name__ == "__main__":
    main()

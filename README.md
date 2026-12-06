# Neural Net from Scratch

A multilayer perceptron written with **NumPy only**: forward pass, backpropagation, and mini-batch SGD with momentum. No PyTorch, no TensorFlow. Built to show exactly what happens inside a neural network.

## Results

Trained on the scikit-learn **digits** dataset (1,797 handwritten digits, 8×8 pixels):

| Split | Size | Accuracy |
|---|---|---|
| Train | 1,221 | — |
| Validation | 216 | 95.8% |
| **Test** | **360** | **96.9%** |

Architecture: `64 → 128 → 64 → 10` (ReLU hidden layers, softmax output, He initialisation, L2 regularisation).

![Training curves](results/training_curves.png)
![Confusion matrix](results/confusion_matrix.png)

## What's inside

| File | What it does |
|---|---|
| `nn/model.py` | The `MLP` class: ReLU, numerically stable softmax, cross-entropy, backprop, SGD with momentum |
| `train.py` | Splits the data (train / validation / test), trains, and saves metrics and plots to `results/` |
| `tests/test_model.py` | Checks backprop against a numerical gradient, softmax stability, and learning on a toy problem |

The gradient check is the important test: it nudges each weight by a tiny amount, measures how the loss changes, and confirms that backpropagation computes the same slope.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
pytest
```

No downloads needed: the digits dataset ships with scikit-learn.

## Author

**Ammar Yasser** · AI & Machine Learning Engineer · [LinkedIn](https://www.linkedin.com/in/ammar-yasser-42a2713aa)

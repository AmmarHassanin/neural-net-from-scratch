import numpy as np

from nn import MLP
from nn.model import softmax


def test_softmax_rows_sum_to_one_and_survive_large_inputs():
    p = softmax(np.array([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.isfinite(p).all()


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 5))
    y = rng.integers(0, 3, size=6)
    model = MLP([5, 7, 3], seed=1, l2=1e-3)
    gW, _ = model.gradients(X, y)

    eps = 1e-6
    for layer in range(len(model.W)):
        for i, j in [(0, 0), (1, 2), (2, 1)]:
            orig = model.W[layer][i, j]
            model.W[layer][i, j] = orig + eps
            up = model.loss(X, y)
            model.W[layer][i, j] = orig - eps
            down = model.loss(X, y)
            model.W[layer][i, j] = orig
            assert abs((up - down) / (2 * eps) - gW[layer][i, j]) < 1e-6


def test_learns_a_separable_problem():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.5, size=(100, 2)), rng.normal(2, 0.5, size=(100, 2))])
    y = np.array([0] * 100 + [1] * 100)
    model = MLP([2, 8, 2], seed=0)
    model.fit(X, y, epochs=20, lr=0.1)
    assert (model.predict(X) == y).mean() > 0.97

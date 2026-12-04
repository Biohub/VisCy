import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist, pdist

from viscy_utils.evaluation.mmd import compute_mmd_unbiased, median_heuristic


def test_even_distance_median():
    points = np.array([[0.0], [1.0], [4.0], [10.0]])
    expected = np.median(pdist(points, "sqeuclidean"))
    assert median_heuristic(points[:2], points[2:]) == pytest.approx(expected)


def test_mmd_agrees_with_double_precision_reference_after_translation():
    rng = np.random.default_rng(312)
    x, y = rng.normal(size=(48, 5)), rng.normal(size=(32, 5))
    bandwidth = np.median(pdist(np.vstack([x, y]), "sqeuclidean"))

    def kernel(a, b):
        return np.exp(-cdist(a, b, "sqeuclidean") / (2 * bandwidth))

    def within(a):
        k = kernel(a, a)
        return (k.sum() - k.trace()) / (len(a) * (len(a) - 1))

    expected = within(x) + within(y) - 2 * kernel(x, y).mean()
    assert compute_mmd_unbiased(x + 1000, y + 1000, bandwidth) == pytest.approx(expected, abs=1e-12)


def test_mmd_device_selection(monkeypatch):
    from viscy_utils.evaluation.mmd import _resolve_device

    for available in (False, True):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        assert _resolve_device(None) == torch.device("cuda" if available else "cpu")
        assert _resolve_device("cpu") == torch.device("cpu")
        assert _resolve_device("cuda:1") == torch.device("cuda:1")

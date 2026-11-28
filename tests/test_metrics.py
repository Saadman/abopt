"""Metrics, against values computable by hand."""

import numpy as np

from abopt.surrogate import (
    enrichment_at_k,
    pearson,
    precision_at_k,
    rmse,
    spearman,
)


def test_spearman_perfect_and_inverse():
    a = [1, 2, 3, 4, 5]
    assert spearman(a, a) == 1.0
    assert spearman(a, a[::-1]) == -1.0


def test_spearman_is_rank_based_not_linear():
    """A monotone but non-linear relation must still give exactly 1.0."""
    a = [1, 2, 3, 4, 5]
    b = [1, 4, 9, 16, 25]
    assert spearman(a, b) == 1.0
    assert pearson(a, b) < 1.0


def test_spearman_handles_ties():
    """27 of our labels are censored at exactly 8.0, so ties must average."""
    a = [1.0, 1.0, 2.0, 3.0]
    b = [5.0, 5.0, 6.0, 7.0]
    assert abs(spearman(a, b) - 1.0) < 1e-12


def test_rmse():
    assert rmse([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert abs(rmse([0.0, 0.0], [1.0, 1.0]) - 1.0) < 1e-12


def test_precision_at_k_counts_improvers():
    # ddG < 0 means improved binding. Ranking ascending by prediction.
    y_true = np.array([-1.0, -0.5, 0.5, 1.0])
    y_pred = np.array([0.0, 1.0, 2.0, 3.0])   # perfect ordering
    assert precision_at_k(y_true, y_pred, k=2) == 1.0
    assert precision_at_k(y_true, y_pred, k=4) == 0.5


def test_precision_at_k_with_bad_predictor():
    y_true = np.array([-1.0, -0.5, 0.5, 1.0])
    y_pred = np.array([3.0, 2.0, 1.0, 0.0])   # exactly inverted
    assert precision_at_k(y_true, y_pred, k=2) == 0.0


def test_enrichment_is_one_for_random_ordering():
    """Base rate 50%: a predictor achieving 50% precision must score 1.0x."""
    y_true = np.array([-1.0, -1.0, 1.0, 1.0])
    y_pred = np.array([0.0, 2.0, 1.0, 3.0])   # top-2 contains one improver
    assert abs(enrichment_at_k(y_true, y_pred, k=2) - 1.0) < 1e-12


def test_k_larger_than_n_is_clamped():
    y_true = np.array([-1.0, 1.0])
    y_pred = np.array([0.0, 1.0])
    assert precision_at_k(y_true, y_pred, k=99) == 0.5

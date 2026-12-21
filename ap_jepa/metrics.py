"""Factor recovery metrics for frozen representations."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def correlation_matrix(embedding, factors):
    """Return absolute Pearson correlations between coordinates and factors."""
    # Convert the inputs to float arrays
    embedding = np.asarray(embedding, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)

    # Validate the number of samples
    if embedding.shape[0] != factors.shape[0]:
        raise ValueError(f"sample counts differ: {embedding.shape[0]} and {factors.shape[0]}")

    # Standardize every column
    standard_embedding = (embedding - embedding.mean(axis=0)) / (embedding.std(axis=0) + 1e-12)
    standard_factors = (factors - factors.mean(axis=0)) / (factors.std(axis=0) + 1e-12)

    return np.abs(standard_embedding.T @ standard_factors) / embedding.shape[0]


def match_coordinates(embedding, factors):
    """Match each factor to one coordinate with the Hungarian algorithm."""
    # Compute the correlation of every coordinate and factor
    correlations = correlation_matrix(embedding, factors)

    # Find the best one-to-one matching
    coordinate_indices, factor_indices = linear_sum_assignment(-correlations)

    return correlations, coordinate_indices, factor_indices


def mean_correlation_coefficient(embedding, factors):
    """Return the mean matched correlation (MCC)."""
    correlations, coordinate_indices, factor_indices = match_coordinates(embedding, factors)
    return float(correlations[coordinate_indices, factor_indices].mean())


def single_coordinate_r2(embedding, factors):
    """Return the mean R2 of an affine fit of each factor on its matched coordinate."""
    correlations, coordinate_indices, factor_indices = match_coordinates(embedding, factors)
    return float((correlations[coordinate_indices, factor_indices] ** 2).mean())


def full_readout_r2(train_embedding, train_factors, test_embedding, test_factors, ridge_strength=10.0):
    """Return the mean held-out R2 of a ridge probe on all coordinates."""
    # Standardize with training statistics
    center = train_embedding.mean(axis=0)
    scale = train_embedding.std(axis=0) + 1e-12
    train_inputs = (train_embedding - center) / scale
    test_inputs = (test_embedding - center) / scale

    # Fit the ridge probe
    factor_mean = train_factors.mean(axis=0)
    gram_matrix = train_inputs.T @ train_inputs + ridge_strength * np.eye(train_inputs.shape[1])
    weights = np.linalg.solve(gram_matrix, train_inputs.T @ (train_factors - factor_mean))

    # Score the probe on held-out samples
    predictions = test_inputs @ weights + factor_mean
    residual = ((test_factors - predictions) ** 2).sum(axis=0)
    total = ((test_factors - test_factors.mean(axis=0)) ** 2).sum(axis=0)
    return float((1.0 - residual / total).mean())

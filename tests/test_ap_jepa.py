"""Check the core package against the statements of the paper."""

import sys
from pathlib import Path

import numpy as np
import torch

# Make the package importable from a fresh clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ap_jepa import PairSIGReg
from ap_jepa import TemporalAlignment
from ap_jepa import anisotropic_prediction_loss
from ap_jepa import decompose_prediction_loss
from ap_jepa import dense_prediction_loss
from ap_jepa import fit_anisotropic_predictor
from ap_jepa import mean_correlation_coefficient


def sample_factor_pairs(sample_count, lag_correlations):
    """Sample consecutive states of independent Gaussian factors."""
    lag_correlations = torch.tensor(lag_correlations, dtype=torch.float64)
    factors = torch.randn(sample_count, len(lag_correlations), dtype=torch.float64)
    noise = torch.randn_like(factors)
    next_factors = lag_correlations * factors + torch.sqrt(1.0 - lag_correlations.pow(2)) * noise
    return factors, next_factors


def build_rotation(angle):
    """Build a 2-D rotation matrix."""
    angle = torch.tensor(angle, dtype=torch.float64)
    first_row = torch.stack([angle.cos(), -angle.sin()])
    second_row = torch.stack([angle.sin(), angle.cos()])
    return torch.stack([first_row, second_row])


def test_coefficients_match_lag_correlations():
    """The fitted coefficients recover the lag-one correlations."""
    torch.manual_seed(0)
    factors, next_factors = sample_factor_pairs(200000, [0.9, 0.5])
    coefficients = fit_anisotropic_predictor(factors, next_factors)
    assert torch.allclose(coefficients, torch.tensor([0.9, 0.5], dtype=torch.float64), atol=0.01)


def test_only_anisotropic_loss_sees_rotation():
    """A rotation changes the anisotropic loss and leaves the dense loss unchanged."""
    torch.manual_seed(0)
    factors, next_factors = sample_factor_pairs(200000, [0.9, 0.5])
    rotation = build_rotation(np.pi / 4)
    rotated, next_rotated = factors @ rotation.T, next_factors @ rotation.T

    # Compare the dense loss in both bases
    dense_difference = dense_prediction_loss(rotated, next_rotated) - dense_prediction_loss(factors, next_factors)
    assert abs(float(dense_difference)) < 1e-6

    # Compare the anisotropic loss with Eq. 4
    loss_difference = anisotropic_prediction_loss(rotated, next_rotated)
    loss_difference = loss_difference - anisotropic_prediction_loss(factors, next_factors)
    expected_difference = 0.5 * (0.9 - 0.5) ** 2 / 2
    assert abs(float(loss_difference) - expected_difference) < 0.005


def test_decomposition_matches_rotation_formula():
    """The cross-talk term follows Eq. 4 and the dense term is invariant."""
    lagged_covariance = torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
    base_dense_term, base_cross_talk_term = decompose_prediction_loss(lagged_covariance)
    assert abs(float(base_cross_talk_term)) < 1e-12

    for angle in [0.2, 0.7, 1.3]:
        rotation = build_rotation(angle)
        dense_term, cross_talk_term = decompose_prediction_loss(rotation @ lagged_covariance @ rotation.T)
        expected_cross_talk = 0.5 * (0.9 - 0.5) ** 2 * np.sin(2 * angle) ** 2
        assert abs(float(dense_term - base_dense_term)) < 1e-12
        assert abs(float(cross_talk_term) - expected_cross_talk) < 1e-12


def test_pair_term_rejects_harmonic():
    """The joint statistic is larger for a nonlinear harmonic than for the true factors."""
    torch.manual_seed(0)
    factors, next_factors = sample_factor_pairs(4096, [0.95, 0.7])
    factors, next_factors = factors.float(), next_factors.float()
    regularizer = PairSIGReg(slice_count=256)

    # Replace the fast factor with the squared slow factor
    harmonic = torch.stack([factors[:, 0], (factors[:, 0] ** 2 - 1) / np.sqrt(2)], dim=1)
    next_harmonic = torch.stack([next_factors[:, 0], (next_factors[:, 0] ** 2 - 1) / np.sqrt(2)], dim=1)

    # Compare both statistics
    factor_statistic = regularizer.joint_statistic(factors, next_factors)
    harmonic_statistic = regularizer.joint_statistic(harmonic, next_harmonic)
    assert float(harmonic_statistic) > 10 * float(factor_statistic)


def test_posthoc_alignment_recovers_linear_mixture():
    """The post-hoc map undoes an invertible linear mixing without labels."""
    torch.manual_seed(0)
    factors, next_factors = sample_factor_pairs(50000, [0.95, 0.8, 0.5])
    mixing_matrix = torch.randn(3, 3, dtype=torch.float64)
    embedding, next_embedding = factors @ mixing_matrix, next_factors @ mixing_matrix

    # Fit the map and score the matched correlations
    alignment = TemporalAlignment().fit(embedding.numpy(), next_embedding.numpy())
    aligned_embedding = alignment.transform(embedding.numpy())
    assert mean_correlation_coefficient(aligned_embedding, factors.numpy()) > 0.99
    assert np.allclose(alignment.lag_correlations, [0.95, 0.8, 0.5], atol=0.02)

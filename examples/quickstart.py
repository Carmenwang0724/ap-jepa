"""Show the rotational ambiguity and its closed-form fix on toy factors.

Usage:
    python examples/quickstart.py
"""

import sys
from pathlib import Path

import torch

# Make the package importable from a fresh clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ap_jepa import TemporalAlignment
from ap_jepa import anisotropic_prediction_loss
from ap_jepa import dense_prediction_loss
from ap_jepa import mean_correlation_coefficient


def sample_factor_pairs(sample_count, lag_correlations):
    """Sample consecutive states of independent Ornstein-Uhlenbeck factors."""
    # Draw the current state
    factors = torch.randn(sample_count, len(lag_correlations))

    # Step every factor at its own rate
    noise = torch.randn_like(factors)
    next_factors = lag_correlations * factors + torch.sqrt(1.0 - lag_correlations.pow(2)) * noise

    return factors, next_factors


def build_rotation(angle_degrees):
    """Build a 2-D rotation matrix."""
    angle = torch.deg2rad(torch.tensor(angle_degrees))
    first_row = torch.stack([angle.cos(), -angle.sin()])
    second_row = torch.stack([angle.sin(), angle.cos()])
    return torch.stack([first_row, second_row])


def print_scores(name, embedding, next_embedding, factors):
    """Print both prediction losses and the factor recovery."""
    dense_loss = dense_prediction_loss(embedding, next_embedding)
    anisotropic_loss = anisotropic_prediction_loss(embedding, next_embedding)
    recovery = mean_correlation_coefficient(embedding.numpy(), factors.numpy())
    print(f"{name:<22}{dense_loss:>12.4f}{anisotropic_loss:>18.4f}{recovery:>8.3f}")


def main():
    """Compare the factor basis, a rotated basis and the realigned basis."""
    # Set the experiment options
    seed = 0
    sample_count = 50000
    lag_correlations = torch.tensor([0.95, 0.50])
    rotation_degrees = 45.0

    # Sample factors that move at different rates
    torch.manual_seed(seed)
    factors, next_factors = sample_factor_pairs(sample_count, lag_correlations)

    # Rotate the factors into an entangled representation
    rotation = build_rotation(rotation_degrees)
    rotated, next_rotated = factors @ rotation.T, next_factors @ rotation.T

    # Realign the representation without factor labels
    alignment = TemporalAlignment().fit(rotated.numpy(), next_rotated.numpy())
    aligned = torch.from_numpy(alignment.transform(rotated.numpy())).float()
    next_aligned = torch.from_numpy(alignment.transform(next_rotated.numpy())).float()

    # Print the comparison
    print(f"{'basis':<22}{'dense loss':>12}{'anisotropic loss':>18}{'MCC':>8}")
    print_scores("true factors", factors, next_factors, factors)
    print_scores("rotated", rotated, next_rotated, factors)
    print_scores("post-hoc aligned", aligned, next_aligned, factors)


if __name__ == "__main__":
    main()

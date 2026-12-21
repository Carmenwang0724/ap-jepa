"""Sliced Gaussianity regularizers for single embeddings and embedding pairs."""

import torch
from torch import nn


class SlicedGaussianityTest(nn.Module):
    """Compare the characteristic function of random projections with a Gaussian."""

    def __init__(self, slice_count=256, knot_count=17, maximum_frequency=3.0):
        super().__init__()

        # Validate the quadrature settings
        if slice_count < 1:
            raise ValueError(f"slice_count must be positive, got {slice_count}")
        if knot_count < 2:
            raise ValueError(f"knot_count must be at least 2, got {knot_count}")

        # Build the frequency grid
        self.slice_count = slice_count
        frequencies = torch.linspace(0.0, maximum_frequency, knot_count)
        spacing = maximum_frequency / (knot_count - 1)

        # Build trapezoid weights over the symmetric frequency range
        quadrature_weights = torch.full((knot_count,), 2.0 * spacing)
        quadrature_weights[0] = spacing
        quadrature_weights[-1] = spacing
        quadrature_weights = quadrature_weights * torch.exp(-frequencies.pow(2) / 2.0)

        # Register the grid with the module
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("quadrature_weights", quadrature_weights)

    def sample_directions(self, dimension, reference):
        """Draw unit-norm projection directions."""
        # Sample Gaussian directions
        directions = torch.randn(dimension, self.slice_count, dtype=reference.dtype, device=reference.device)

        # Normalize every direction
        return directions / directions.norm(dim=0, keepdim=True)

    def forward(self, samples, covariance=None):
        """Return the mismatch to N(0, I), or to N(0, covariance) when it is given."""
        # Project the samples onto random directions
        directions = self.sample_directions(samples.shape[1], samples)
        projections = samples @ directions

        # Compute the target variance along each direction
        if covariance is None:
            variances = torch.ones(self.slice_count, dtype=samples.dtype, device=samples.device)
        else:
            variances = (directions * (covariance @ directions)).sum(dim=0)

        # Evaluate the empirical characteristic function
        angles = projections.unsqueeze(-1) * self.frequencies
        real_part = angles.cos().mean(dim=0)
        imaginary_part = angles.sin().mean(dim=0)

        # Evaluate the Gaussian characteristic function
        target = torch.exp(-variances.unsqueeze(-1) * self.frequencies.pow(2) / 2.0)

        # Integrate the squared error over frequencies
        squared_error = (real_part - target).pow(2) + imaginary_part.pow(2)
        statistic = squared_error @ self.quadrature_weights

        # Scale by the batch size as in SIGReg
        return statistic.mean() * samples.shape[0]


class SIGReg(nn.Module):
    """Push each embedding toward N(0, I) (Balestriero and LeCun, 2025)."""

    def __init__(self, slice_count=256):
        super().__init__()
        self.gaussianity_test = SlicedGaussianityTest(slice_count=slice_count)

    def forward(self, embedding, next_embedding):
        """Return the marginal statistic of both time steps stacked together."""
        # Stack both time steps along the batch axis
        stacked_embeddings = torch.cat([embedding, next_embedding], dim=0)

        return self.gaussianity_test(stacked_embeddings)


class PairSIGReg(nn.Module):
    """Push consecutive embeddings toward a joint Gaussian with fitted covariance (Eq. 9)."""

    def __init__(self, slice_count=256, pair_weight=1.0):
        super().__init__()

        # Validate the pair weight
        if pair_weight < 0:
            raise ValueError(f"pair_weight must be non-negative, got {pair_weight}")

        # Build the marginal and joint tests
        self.pair_weight = pair_weight
        self.marginal_regularizer = SIGReg(slice_count=slice_count)
        self.joint_test = SlicedGaussianityTest(slice_count=slice_count)

    def joint_statistic(self, embedding, next_embedding):
        """Return the joint Gaussianity statistic of the stacked pair."""
        # Stack both time steps along the feature axis
        pair = torch.cat([embedding, next_embedding], dim=1)
        pair = pair - pair.mean(dim=0, keepdim=True)

        # Fit the covariance of the pair
        pair_covariance = pair.T @ pair / pair.shape[0]

        return self.joint_test(pair, covariance=pair_covariance)

    def forward(self, embedding, next_embedding):
        """Return the marginal statistic plus the weighted joint statistic."""
        # Compute the marginal statistic
        marginal_statistic = self.marginal_regularizer(embedding, next_embedding)

        # Add the weighted joint statistic
        joint_statistic = self.joint_statistic(embedding, next_embedding)
        return marginal_statistic + self.pair_weight * joint_statistic

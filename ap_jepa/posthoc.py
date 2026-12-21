"""Post-hoc temporal alignment of a frozen representation."""

import numpy as np


class TemporalAlignment:
    """Whiten frozen embeddings and rotate them to the eigenbasis of their lagged covariance.

    The rotation coincides with AMUSE (Tong et al., 1991).
    """

    def __init__(self, variance_floor=1e-8):
        self.variance_floor = variance_floor
        self.mean = None
        self.projection = None
        self.lag_correlations = None

    def fit(self, embedding, next_embedding):
        """Fit the map on consecutive embeddings, without factor labels."""
        # Convert the inputs to float arrays
        embedding = np.asarray(embedding, dtype=np.float64)
        next_embedding = np.asarray(next_embedding, dtype=np.float64)

        # Validate the input shapes
        if embedding.ndim != 2 or embedding.shape != next_embedding.shape:
            raise ValueError(
                f"expected two (samples, dimension) arrays of one shape, got {embedding.shape} "
                f"and {next_embedding.shape}"
            )

        # Center both time steps with one shared mean
        stacked_embeddings = np.concatenate([embedding, next_embedding], axis=0)
        self.mean = stacked_embeddings.mean(axis=0)
        centered = embedding - self.mean
        next_centered = next_embedding - self.mean

        # Compute the pooled covariance
        sample_count = embedding.shape[0]
        covariance = (centered.T @ centered + next_centered.T @ next_centered) / (2 * sample_count)

        # Build the whitening matrix
        variances, directions = np.linalg.eigh(covariance)
        variances = np.maximum(variances, self.variance_floor * variances.max())
        whitening_matrix = directions / np.sqrt(variances)

        # Compute the symmetrized lagged covariance
        lagged_covariance = (centered @ whitening_matrix).T @ (next_centered @ whitening_matrix) / sample_count
        lagged_covariance = (lagged_covariance + lagged_covariance.T) / 2

        # Rotate to its eigenbasis, slowest coordinate first
        eigenvalues, rotation = np.linalg.eigh(lagged_covariance)
        order = np.argsort(-eigenvalues)
        self.lag_correlations = eigenvalues[order]
        self.projection = whitening_matrix @ rotation[:, order]

        return self

    def transform(self, embedding):
        """Apply the fitted map to embeddings."""
        # Check that the map is fitted
        if self.projection is None:
            raise ValueError("call fit before transform")

        return (np.asarray(embedding, dtype=np.float64) - self.mean) @ self.projection

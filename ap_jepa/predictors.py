"""Closed-form linear predictors and their prediction losses."""

import torch


def check_embedding_pair(embedding, next_embedding):
    """Validate a pair of (batch, dimension) embeddings."""
    # Check the number of axes
    if embedding.ndim != 2:
        raise ValueError(f"embedding must be 2-D (batch, dimension), got shape {tuple(embedding.shape)}")

    # Check that both time steps match
    if embedding.shape != next_embedding.shape:
        raise ValueError(
            f"embedding pair must share one shape, got {tuple(embedding.shape)} "
            f"and {tuple(next_embedding.shape)}"
        )


def fit_anisotropic_predictor(embedding, next_embedding, epsilon=1e-8):
    """Return the closed-form coefficient of every coordinate (Eq. 7)."""
    check_embedding_pair(embedding, next_embedding)

    # Compute the lag-one moment of each coordinate
    cross_moment = (embedding * next_embedding).mean(dim=0)

    # Compute the second moment of each coordinate
    second_moment = embedding.pow(2).mean(dim=0)

    # Divide to get one regression coefficient per coordinate
    return cross_moment / (second_moment + epsilon)


def fit_dense_predictor(embedding, next_embedding, ridge_strength=1e-6):
    """Return the closed-form dense linear predictor matrix."""
    check_embedding_pair(embedding, next_embedding)

    # Build the normal equations
    gram_matrix = embedding.T @ embedding
    cross_matrix = embedding.T @ next_embedding

    # Scale the ridge term by the mean diagonal
    ridge = ridge_strength * (gram_matrix.diagonal().mean() + 1.0)
    identity = torch.eye(gram_matrix.shape[0], dtype=embedding.dtype, device=embedding.device)

    # Solve for the predictor matrix
    return torch.linalg.solve(gram_matrix + ridge * identity, cross_matrix).T


def anisotropic_prediction_loss(embedding, next_embedding):
    """Return the prediction loss of the anisotropic predictor, averaged over coordinates."""
    # Fit the predictor on this batch
    coefficients = fit_anisotropic_predictor(embedding, next_embedding)

    # Measure the squared prediction error
    return (coefficients * embedding - next_embedding).pow(2).mean()


def dense_prediction_loss(embedding, next_embedding):
    """Return the prediction loss of the dense predictor, averaged over coordinates."""
    # Fit the predictor on this batch
    predictor_matrix = fit_dense_predictor(embedding, next_embedding)

    # Measure the squared prediction error
    return (embedding @ predictor_matrix.T - next_embedding).pow(2).mean()


def decompose_prediction_loss(lagged_covariance):
    """Split the loss of a whitened, reversible representation into its two terms (Eq. 8)."""
    # Check that the matrix is square
    if lagged_covariance.ndim != 2 or lagged_covariance.shape[0] != lagged_covariance.shape[1]:
        raise ValueError(f"lagged_covariance must be square, got shape {tuple(lagged_covariance.shape)}")

    # Compute the rotation-invariant dense-predictor term
    dimension = lagged_covariance.shape[0]
    total_energy = lagged_covariance.pow(2).sum()
    dense_term = dimension - total_energy

    # Compute the basis-dependent cross-talk term
    cross_talk_term = total_energy - lagged_covariance.diagonal().pow(2).sum()

    return dense_term, cross_talk_term

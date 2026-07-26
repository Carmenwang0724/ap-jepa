import torch
import torch.nn.functional as F


def whitening_loss(pred_y, y_prime, y, lam_pred=1.0, lam_cov=25.0):
    l_pred = F.mse_loss(pred_y, y_prime)

    y_c = y - y.mean(dim=0)
    n, d = y.shape
    cov = (y_c.T @ y_c) / (n - 1)
    l_cov = ((cov - torch.eye(d, device=y.device)) ** 2).sum() / d

    return lam_pred * l_pred + lam_cov * l_cov


def gaussianity_loss(pred_y, y_prime, y, lam_pred=1.0, lam_cov=25.0, lam_kurt=10.0):
    l_pred = F.mse_loss(pred_y, y_prime)

    y_c = y - y.mean(dim=0)
    n, d = y.shape
    cov = (y_c.T @ y_c) / (n - 1)
    l_cov = ((cov - torch.eye(d, device=y.device)) ** 2).sum() / d

    std = y_c.std(dim=0).clamp(min=1e-4)
    y_std = y_c / std
    kurt = (y_std ** 4).mean(dim=0)
    l_kurt = ((kurt - 3.0) ** 2).mean()

    return lam_pred * l_pred + lam_cov * l_cov + lam_kurt * l_kurt


# Keep old names for backward compat with v3 results
vicreg_loss = whitening_loss
sigreg_loss = gaussianity_loss

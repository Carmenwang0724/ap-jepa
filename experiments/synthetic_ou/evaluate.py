import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def correlation_matrix(h, z):
    h_np = h.detach().cpu().numpy()
    z_np = z.detach().cpu().numpy()
    d = z_np.shape[1]
    C = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            C[i, j] = np.corrcoef(h_np[:, i], z_np[:, j])[0, 1]
    return C


def compute_mcc(h, z):
    C = np.abs(correlation_matrix(h, z))
    row_ind, col_ind = linear_sum_assignment(-C)
    return C[row_ind, col_ind].mean(), row_ind, col_ind


def hermite_content(h, z):
    C = correlation_matrix(h, z)
    C_abs = np.abs(C)
    row_ind, col_ind = linear_sum_assignment(-C_abs)

    z_np = z.detach().cpu().numpy()
    h_np = h.detach().cpu().numpy()

    he2_z1 = z_np[:, 0] ** 2 - 1.0
    k_z2 = np.where(col_ind == 1)[0]
    if len(k_z2) > 0:
        h_for_z2 = row_ind[k_z2[0]]
        he2_content = np.corrcoef(h_np[:, h_for_z2], he2_z1)[0, 1] ** 2
    else:
        he2_content = 0.0

    linear_content = 0.0
    for r, c in zip(row_ind, col_ind):
        linear_content += np.corrcoef(h_np[:, r], z_np[:, c])[0, 1] ** 2
    linear_content /= len(row_ind)

    return {
        "he2_content": float(he2_content),
        "linear_content": float(linear_content),
        "matching": list(zip(row_ind.tolist(), col_ind.tolist())),
    }


def axis_recovery_error(h, z):
    C = correlation_matrix(h, z)
    C_abs = np.abs(C)
    row_ind, col_ind = linear_sum_assignment(-C_abs)

    h_np = h.detach().cpu().numpy()
    z_np = z.detach().cpu().numpy()

    total_err = 0.0
    for r, c in zip(row_ind, col_ind):
        sign = np.sign(C[r, c])
        scale = np.std(z_np[:, c]) / (np.std(h_np[:, r]) + 1e-8)
        aligned = sign * scale * h_np[:, r]
        total_err += np.mean((aligned - z_np[:, c]) ** 2)
    return total_err / len(row_ind)

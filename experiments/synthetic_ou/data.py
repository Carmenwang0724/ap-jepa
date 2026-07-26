import torch
import torch.nn as nn


class MixingFunction(nn.Module):
    def __init__(self, d_latent, d_obs, seed=0):
        super().__init__()
        cpu_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_latent, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, d_obs),
        )
        torch.random.set_rng_state(cpu_state)
        self.requires_grad_(False)

    def forward(self, z):
        return self.net(z)


def generate_ou_pairs(n, rhos, device="cpu"):
    d = len(rhos)
    rhos_t = torch.tensor(rhos, dtype=torch.float32, device=device)
    z = torch.randn(n, d, device=device)
    eps = torch.randn(n, d, device=device)
    z_prime = rhos_t * z + torch.sqrt(1 - rhos_t ** 2) * eps
    return z, z_prime


def make_dataset(n, rhos, mixing, device="cpu"):
    z, z_prime = generate_ou_pairs(n, rhos, device)
    with torch.no_grad():
        x = mixing(z)
        x_prime = mixing(z_prime)
    return x, x_prime, z, z_prime

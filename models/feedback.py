"""Bounded covariance-aware correction with a learned Beta occupancy head."""
import torch
from torch import nn
from torch.nn import functional as F
from utils.geometry import resize

class WienerBayes(nn.Module):
    def __init__(self):
        super().__init__()
        self.posterior = nn.Sequential(nn.Conv2d(36, 32, 1), nn.GELU(), nn.Conv2d(32, 2, 1))
        nn.init.zeros_(self.posterior[-1].weight)
        nn.init.constant_(self.posterior[-1].bias, 0.)
        # A positive definite covariance models dependence among observations.
        self.cholesky = nn.Parameter(torch.eye(4) * .5)
        self.feedback_gain = nn.Parameter(torch.tensor(-2.))

    def forward(self, detail, base, observations):
        p0 = base.float().sigmoid()
        features = torch.cat((detail.float(), p0[:, None], observations), dim=1)
        evidence = self.posterior(F.adaptive_avg_pool2d(features, (10, 10)))
        alpha, beta = (1 + F.softplus(evidence.float())).unbind(1)
        mean = alpha / (alpha + beta)
        variance = mean * (1 - mean) / (alpha + beta + 1)
        # Solve at quarter tile resolution and lift the bounded correction.
        shape = (40, 40)
        observed = torch.cat((resize(observations, shape), resize(mean[:, None], shape)), dim=1)
        state = resize(p0[:, None], shape)[:, 0]
        initial = state
        chol = self.cholesky.float().tril()
        covariance = chol @ chol.T + torch.eye(4, device=base.device) * .01
        noise = covariance[None, None, None].expand(len(base), *shape, 4, 4)
        extra = torch.zeros_like(observed).permute(0, 2, 3, 1)
        extra = torch.stack((extra[..., 0], extra[..., 1], extra[..., 2],
                             resize(variance[:, None], shape)[:, 0]), dim=-1)
        noise = noise + torch.diag_embed(extra)
        for _ in range(2):
            prior_variance = (.1 * state * (1 - state)).clamp_min(.002)
            system = noise + prior_variance[..., None, None]
            rhs = prior_variance[..., None, None].expand(-1, -1, -1, 4, 1)
            gain = torch.linalg.solve(system, rhs).squeeze(-1)
            innovation = observed.permute(0, 2, 3, 1) - state[..., None]
            delta = (gain * innovation).sum(-1)
            # The second pass uses the same evidence, not an independent update.
            # Anchor contraction prevents double-counting it as new information.
            delta = delta - .25 * (state - initial)
            state = (state + self.feedback_gain.sigmoid() * .18 * torch.tanh(delta / .18)).clamp(.001, .999)
        correction = resize((state - initial)[:, None], p0.shape[-2:])[:, 0]
        probability = (p0 + correction).clamp(1e-5, 1 - 1e-5)
        return probability.logit(), {"alpha": alpha, "beta": beta, "covariance": covariance}


def bayesian_loss(posterior, binary):
    # Four-by-four fixed label samples per 32x32 cell, n=16. This deliberately
    # avoids treating all 1024 spatially correlated pixels as independent trials.
    sample = binary[:, 4::8, 4::8].reshape(-1, 10, 4, 10, 4).sum((2, 4)).float()
    a, b = posterior["alpha"], posterior["beta"]
    n = 16.
    log_beta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)
    log_combination = torch.lgamma(sample.new_tensor(n + 1)) - torch.lgamma(sample + 1) - torch.lgamma(n - sample + 1)
    nll = -(log_combination + log_beta(a + sample, b + n - sample) - log_beta(a, b)).mean()
    occupancy = F.avg_pool2d(binary[:, None].float(), 32)[:, 0]
    brier = ((a / (a + b) - occupancy) ** 2).mean()
    return nll / n + brier + 1e-4 * (a + b).mean()

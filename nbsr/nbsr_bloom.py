"""NBSR (trended dispersion) with a contaminated, "bloom", observation model for microbiome data:

    y_ij | z_ij = 0 ~ NB(mu_ij, phi_ij)           z_ij ~ Bernoulli(eps)
    y_ij | z_ij = 1 ~ NB(lambda mu_ij, phi_ij)

z_ij is marginalised in closed form (distributions.log_nb_bloom_mixture), so the mode, the closed-form
beta gradient / Hessian and the Laplace step are unchanged apart from the per-observation derivatives,
which are responsibility-weighted mixtures of the NB ones (distributions.nb_bloom_log_density_derivatives).

Motivation: in real species-level profiles a feature's counts are mostly near zero with an occasional
sample carrying 10-100x the typical share (one individual's bloom). The NB with a single dispersion
matches that variance but not its tail, so a bloom in one group looks like a group effect with a small
posterior sd. The mixture gives those observations a second home, and the responsibility
P(z_ij = 1 | y) is the weight by which they are discounted in the mean model.

Parameters (global, fitted with everything else): logit eps ~ N(logit eps_init, eps_prior_sd),
log lambda ~ N(log lambda_init, lambda_prior_sd). Both are held at the mode in the Hessian, like the
dispersion model's parameters.
"""
import math

import torch

from nbsr.distributions import log_nb_bloom_mixture, nb_bloom_log_density_derivatives, nb_bloom_responsibility, log_normal
from nbsr.nbsr_dispersion import NBSRTrended


class NBSRBloom(NBSRTrended):

    def __init__(self, X, Y, disp_model, beta_prior_sd=10.0, pivot=False, centred_prior=False, shift_prior_sd=100.0,
                 eps_init=0.01, eps_prior_sd=1.0, lambda_init=30.0, lambda_prior_sd=1.0):
        super().__init__(X, Y, disp_model, beta_prior_sd=beta_prior_sd, pivot=pivot,
                         centred_prior=centred_prior, shift_prior_sd=shift_prior_sd)
        assert 0 < eps_init < 1 and lambda_init > 1
        self.logit_eps = torch.nn.Parameter(torch.tensor(math.log(eps_init / (1 - eps_init)), dtype=torch.float64))
        self.log_lambda = torch.nn.Parameter(torch.tensor(math.log(lambda_init), dtype=torch.float64))
        self.register_buffer("logit_eps_prior", torch.tensor([math.log(eps_init / (1 - eps_init)), eps_prior_sd], dtype=torch.float64))
        self.register_buffer("log_lambda_prior", torch.tensor([math.log(lambda_init), lambda_prior_sd], dtype=torch.float64))

    @property
    def eps(self):
        return torch.sigmoid(self.logit_eps)

    @property
    def lam(self):
        return torch.exp(self.log_lambda)

    def log_likelihood(self, pi, phi):
        return log_nb_bloom_mixture(self.Y, self.s[:, None] * pi, phi, self.eps, self.lam).sum()

    def log_bloom_prior(self):
        return (log_normal(self.logit_eps, self.logit_eps_prior[0], self.logit_eps_prior[1])
                + log_normal(self.log_lambda, self.log_lambda_prior[0], self.log_lambda_prior[1]))

    def log_posterior(self, beta):
        return super().log_posterior(beta) + self.log_bloom_prior()

    def _density_derivatives(self, mu, phi, second):
        return nb_bloom_log_density_derivatives(self.Y, mu, phi, self.eps.detach(), self.lam.detach(), second=second)

    def responsibilities(self, beta=None):
        """P(z_ij = 1 | y) at beta (default: the fitted beta), (N, J)."""
        beta = self.beta if beta is None else beta
        with torch.no_grad():
            pi, _ = self.predict(beta, self.X)
            return nb_bloom_responsibility(self.Y, self.s[:, None] * pi, self.dispersion(pi), self.eps, self.lam)

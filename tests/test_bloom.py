"""Contaminated ("bloom") NB observation model: closed-form derivatives against autograd."""
import numpy as np
import torch

import nbsr.dispersion as dm
import nbsr.nbsr_bloom as nbb
from nbsr.distributions import log_nb_bloom_mixture, log_negbinomial, nb_bloom_log_density_derivatives
from tests.test_hessian_kron import _data


def _bloom_model(pivot):
    X, Y, _, W = _data()
    disp = dm.DispersionModel(Y.shape[1], W=W)
    with torch.no_grad():
        torch.manual_seed(1)
        disp.b_0.fill_(-0.5); disp.b_pi.fill_(1.3)
        disp.z_bj.copy_(torch.randn(Y.shape[1], dtype=torch.float64)); disp.kappa_bj.fill_(0.2)
        disp.b_w.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
    return nbb.NBSRBloom(X, Y, disp_model=disp, beta_prior_sd=1.0, pivot=pivot, eps_init=0.05, lambda_init=8.0)


def test_mixture_density_reduces_to_nb_at_eps_zero():
    y = torch.tensor([0., 3., 40.], dtype=torch.float64); mu = torch.tensor([2., 2., 2.], dtype=torch.float64)
    phi, eps, lam = torch.tensor(0.5, dtype=torch.float64), torch.tensor(1e-300, dtype=torch.float64), torch.tensor(20., dtype=torch.float64)
    torch.testing.assert_close(log_nb_bloom_mixture(y, mu, phi, eps, lam), log_negbinomial(y, mu, phi))
    # a 20x count is far more likely under the bloom component
    eps = torch.tensor(0.01, dtype=torch.float64)
    assert log_nb_bloom_mixture(y, mu, phi, eps, lam)[2] > log_negbinomial(y, mu, phi)[2] + 3


def test_elementwise_derivatives_match_autograd():
    y = torch.tensor([0., 1., 5., 60., 300.], dtype=torch.float64)
    u = torch.log(torch.tensor([0.5, 2., 4., 3., 10.], dtype=torch.float64)).requires_grad_(True)
    v = torch.log(torch.tensor([0.2, 0.5, 1., 2., 0.1], dtype=torch.float64)).requires_grad_(True)
    eps, lam = torch.tensor(0.02, dtype=torch.float64), torch.tensor(25., dtype=torch.float64)
    f = lambda u, v: log_nb_bloom_mixture(y, torch.exp(u), torch.exp(v), eps, lam).sum()
    l = f(u, v)
    gu, gv = torch.autograd.grad(l, (u, v), create_graph=True)
    H = torch.autograd.functional.hessian(f, (u, v))
    l_u, l_v, l_uu, l_uv, l_vv = nb_bloom_log_density_derivatives(y, torch.exp(u).detach(), torch.exp(v).detach(), eps, lam)
    torch.testing.assert_close(l_u, gu.detach()); torch.testing.assert_close(l_v, gv.detach())
    torch.testing.assert_close(l_uu, torch.diagonal(H[0][0]).detach())
    torch.testing.assert_close(l_uv, torch.diagonal(H[0][1]).detach())
    torch.testing.assert_close(l_vv, torch.diagonal(H[1][1]).detach())


def _check_model(pivot):
    model = _bloom_model(pivot)
    with torch.no_grad():
        model.beta_prior_sd.copy_(torch.linspace(0.5, 2.0, model.covariate_count, dtype=torch.float64))
    beta = model.beta.detach().clone().requires_grad_(True)
    expected = torch.autograd.grad(model.log_likelihood_beta(beta), beta)[0]
    actual = model.log_lik_gradient(beta.detach())
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-9 * expected.abs().max())
    beta = beta.detach()
    expected = torch.autograd.functional.hessian(model.log_posterior, beta)
    actual = model.log_posterior_hessian(beta)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8 * expected.abs().max())
    r = model.responsibilities(beta)
    assert r.shape == model.Y.shape and (r >= 0).all() and (r <= 1).all()


def test_gradient_and_hessian_match_autograd():
    _check_model(False)


def test_gradient_and_hessian_match_autograd_pivot():
    _check_model(True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)

"""Centred (CLR) prior on beta: closed-form gradient / Hessian against autograd, and the induced prior on the
reference's CLR coefficient is the same as every other feature's."""
import pytest
import torch

import nbsr.negbinomial_model as nbm
from nbsr.distributions import log_normal
from tests.test_bloom import _bloom_model
from tests.test_hessian_kron import _data, _trended_model


def _models(pivot):
    X, Y, phi, _ = _data()
    base = nbm.NegativeBinomialRegressionModel(X, Y, beta_prior_sd=[2.0, 0.7, 1.3], dispersion=phi, pivot=pivot,
                                               centred_prior=True, shift_prior_sd=5.0)
    trended = _trended_model(pivot); trended.centred_prior = True
    bloom = _bloom_model(pivot); bloom.centred_prior = True
    for m in (trended, bloom):
        with torch.no_grad():
            m.beta_prior_sd.copy_(torch.tensor([2.0, 0.7, 1.3], dtype=torch.float64)); m.shift_prior_sd.fill_(5.0)
    return {"base": base, "trended": trended, "bloom": bloom}


@pytest.mark.parametrize("name", ["base", "trended", "bloom"])
@pytest.mark.parametrize("pivot", [False, True])
def test_prior_gradient_and_posterior_hessian_match_autograd(name, pivot):
    model = _models(pivot)[name]
    beta = model.beta.detach().clone().requires_grad_(True)
    expected = torch.autograd.grad(model.log_beta_prior(beta), beta)[0]
    torch.testing.assert_close(model.log_beta_prior_gradient(beta.detach()), expected)
    beta = beta.detach()
    expected = torch.autograd.functional.hessian(model.log_posterior, beta)
    actual = model.log_posterior_hessian(beta)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8 * expected.abs().max())


def test_log_prior_matches_explicit_formula_with_reference():
    model = _models(True)["base"]
    beta = torch.randn(model.covariate_count * model.dim, dtype=torch.float64)
    b = torch.cat([beta.reshape(model.covariate_count, model.dim), torch.zeros(model.covariate_count, 1, dtype=torch.float64)], 1)
    sd, tau = model.beta_prior_sd, model.shift_prior_sd
    expected = sum(log_normal(b[d] - b[d].mean(), torch.tensor(0.0, dtype=torch.float64), sd[d]).sum()
                   + log_normal(b[d].mean(), torch.tensor(0.0, dtype=torch.float64), tau) for d in range(model.covariate_count))
    torch.testing.assert_close(model.log_beta_prior(beta), expected)


def test_reference_clr_coefficient_is_not_pinned():
    """The prior is Gaussian in beta, so its covariance is -H^-1. Mapped to the J CLR coefficients (reference
    included), the iid ALR prior gives the reference a variance sd^2 K/J^2 against sd^2 (1 - 2/J + K/J^2) for the
    others; the centred prior gives every feature sd^2 (1 - 1/J)."""
    X, Y, phi, _ = _data(); J = Y.shape[1]; K = J - 1
    C = torch.cat([torch.eye(K, dtype=torch.float64), torch.zeros(1, K, dtype=torch.float64)]) - 1.0 / J   # CLR = C beta
    for centred in (False, True):
        model = nbm.NegativeBinomialRegressionModel(X, Y, beta_prior_sd=1.0, dispersion=phi, pivot=True,
                                                    centred_prior=centred, shift_prior_sd=1e3)
        H = model.log_beta_prior_hessian(torch.zeros(3 * K, dtype=torch.float64))[K:2 * K, K:2 * K]  # covariate 1
        var = torch.diagonal(C @ torch.linalg.inv(-H) @ C.T)
        if centred:
            torch.testing.assert_close(var, torch.full((J,), 1.0 - 1.0 / J, dtype=torch.float64), rtol=1e-4, atol=1e-4)
        else:
            assert abs(var[-1] - K / J ** 2) < 1e-9 and abs(var[0] - (1 - 2 / J + K / J ** 2)) < 1e-9
            assert var[-1] < var[0] / 2

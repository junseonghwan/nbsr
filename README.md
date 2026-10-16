# NBSR: Negative Binomial Softmax Regression

NBSR is a compositional model for sequencing counts (microRNA, microbiome, surface proteins, any assay whose
counts sum to a library size). The composition `pi_i = softmax(x_i' beta)` of a sample is a function of its
covariates, and each count is negative binomial with mean `s_i pi_ij` and its own dispersion. Inference is on
log relative-abundance ratios between covariate levels, with standard errors from the Hessian of the log
posterior at the mode. The package also contains a feature-wise NB regression (`nbsr.fnb_stats`) used for
method comparisons.

Paper: https://doi.org/10.1093/biostatistics/kxag012

## Installation

```bash
git clone https://github.com/junseonghwan/nbsr.git
cd nbsr
python -m pip install -e .      # installs the `nbsr` command; -e for development
pytest tests                    # 63 tests
```

`requirements.txt` pins a set of versions known to work together (`pip install -r requirements.txt` first if
the loose requirements of `setup.py` pull in something incompatible).

## Quick start

A data directory `DATA` with `Y.csv` (counts) and `X.csv` (sample metadata, see below), a two-level covariate
`trt` in `X.csv` with levels `null` and `alt`:

```bash
nbsr train DATA trt --pivot                                              # fit: DATA/prior/prior.json, DATA/nbsr_*.csv
nbsr results DATA trt alt null --absolute_fc --laplace_draws 2000       # DATA/trt__alt_vs_null/
```

`train` runs the two stages of the workflow (`prior`, then `fit`) in one go; `results` turns the fit into
per-feature tables for the contrast `alt` vs `null`: `contrast.csv`, and `nbsr_results.csv` with the
compositional shift removed (`--absolute_fc`, recommended). Several covariates are given as
`nbsr train DATA trt batch ...`. The example below on `data/test` (200 features, 20 samples) runs in under a
minute.

## Input files

A data directory with

- `Y.csv`: counts, one row per feature and one column per sample (first column holds the feature names).
- `X.csv`: sample metadata, one row per sample in the same order as the columns of `Y.csv`, with a header
  naming the covariates. Categorical covariates are dummy-coded with the first level (alphabetical) as the
  reference.

## Models

`NegativeBinomialRegressionModel` (`nbsr/negbinomial_model.py`) has one dispersion per feature, either free
(with an optional log-normal prior around the dispersion model) or fixed from a `dispersion.csv` file.

`NBSRTrended` (`nbsr/nbsr_dispersion.py`) ties the dispersion to the fitted composition through the
dispersion model of `nbsr/dispersion.py`:

    log phi_ij = b_0 + b_j + b_pi * logit(pi_ij) + w_i' b_w

with a per-feature offset `b_j = sigma_bj z_j` (hierarchical scale, half-normal prior on `sigma_bj`),
`b_pi ~ N(1, 0.1)` and external per-sample covariates `W` taken from columns of `X.csv`. This is the model of
the NBSR-HMC Stan implementation; the CLI fits its posterior mode.

Both models take `--pivot`, which fixes the last feature's coefficients at zero (reference category, as in the
Stan model). Without it every feature has coefficients and the normal prior on `beta` resolves the softmax
invariance.

Gradients and Hessians of the log posterior are in closed form (`utils.kron_hessian`), so the Hessian of a
model with a few hundred features takes well under a second; it is a dense `(P * J)^2` matrix, so the
approach targets panels of hundreds to a few thousand features.

## Workflow

Two stages, run by two commands (or `train`, which runs both). `nbsr` is the console script installed by
`pip install -e .`; `python nbsr/main.py` is the same program.

```
nbsr prior   DATA var1 [var2 ...] [options]                             # stage 1 -> DATA/prior/prior.json
nbsr fit     DATA var1 [var2 ...] --prior DATA/prior/prior.json [options]   # stage 2 -> DATA/nbsr_*.csv
nbsr train   DATA var1 [var2 ...] [options]                             # both
nbsr results DATA var1 level_numerator level_denominator [options]
```

**Stage 1, `prior`: empirical prior elicitation.** A diffuse fit (prior sd `--stage1_prior_sd`, default 10, on
every covariate, at `--stage1_iterations`, default half of `-i`) gives near-maximum-likelihood coefficients and
their standard errors; for each covariate the prior sd is then set so that a zero-centred normal's upper tail
matches the precision-weighted `--prior_quantile` (default 0.95) of |beta| across features (the DESeq2
recipe). The diffuse fit's outputs (the same files as `fit` writes, below) go to `DATA/prior/` together with
`beta_mode.csv` (its coefficients, covariates by features, usable as Stan inits) and `prior.json`, which
records the sds, their squares as `sigma_beta2` for the Stan model, the fitted dispersion-model parameters,
the path of the checkpoint used as a warm start by `fit`, the features ranked by pooled fitted proportion
(`features_by_abundance`, 0-based column indices of `Y.csv`) and the top-10% reference set (`reference_top10`).
The sd is deliberately not learned jointly with `beta`: the joint mode collapses to the spread of the null
coefficients and over-shrinks the real effects.

With few samples per condition (3 to 5) the joint fit of the dispersion model is unstable. `--dispersion_from
deseq2` fits the dispersion model at the composition implied by PyDESeq2's fitted means (`--eb_iterations`,
`--eb_lr`), saves it as `prior/disp_model.pth`, and marks it in `prior.json` so that `fit` holds it fixed.

**Stage 2, `fit`: inference at fixed prior sds.** Takes the sds (and warm start, and fixed dispersion model
if any) from `--prior prior.json`, or fixed values from `--beta_prior_sd SD [SD ...]` (one value, or one per
covariate with the intercept first; `--beta_prior_sd 1` matches `sigma_beta2 = 1` in the Stan model). Writes
`nbsr_beta.csv`, `nbsr_beta_sd.csv` (the prior sds used), `nbsr_pi.csv`, `nbsr_dispersion.csv`, the
dispersion-model parameters (`nbsr_dispersion_params.csv`, `nbsr_dispersion_bj.csv`, `nbsr_dispersion_bw.csv`),
`checkpoint.pth`, `config.json` and `hessian.npy` into `DATA` (or `--out`). `-r N` runs N initialisations and
keeps the best log posterior.

Options shared by `prior`, `fit` and `train`:

| option | default | meaning |
|---|---|---|
| `-i, --iterations` | 10000 | Adam iterations |
| `-l, --lr` | 0.05 | learning rate (values above 0.2 are rarely stable) |
| `--trended_dispersion` / `--free_dispersion` | trended | dispersion model `b_0 + b_j + b_pi f(pi) + w'b_w`, or one free dispersion per feature |
| `--z_columns NAME` | none | columns of `X.csv` used as external dispersion covariates `W` (repeat for several) |
| `--z_log` | off | log-transform the `--z_columns` first (e.g. library sizes, capture rates) |
| `--z_total_counts` | off | add log total counts per sample as a dispersion covariate |
| `--dispersion_link` | logit | `f`: `logit` (NBSR-HMC) or `log` |
| `--no_feature_offsets` | off | drop the per-feature offsets `b_j` |
| `--b_pi_prior`, `--sigma_bj_prior_sd`, `--sigma_b` | (1, 0.1), 0.5, 1 | priors of the dispersion model |
| `--dispersion_model_file FILE` | none | load a fitted dispersion model and hold it fixed (`--update_dispersion` to optimise it) |
| `--pivot` | off | reference-category parameterisation (last feature's coefficients fixed at zero, as in the Stan model) |

The previous dispersion model `b0 + b1 log pi + b2 log R_i` is the configuration `--dispersion_link log
--no_feature_offsets --z_total_counts --b_pi_prior 0 0.1 --sigma_b 0.1`. A `dispersion.csv` in the data
directory (one value per feature) switches to fixed dispersions.

## Inference

```
nbsr results DATA var1 level_numerator level_denominator --absolute_fc [--laplace_draws 2000] [--ref_top_frac 0.1] [--seed 0]
```

creates `DATA/var1__level_numerator_vs_level_denominator/` containing

- `contrast.csv`, one row per feature: the reference-free CLR contrast `delta_clr` (the coefficient
  difference between the two levels, centred across features, so it does not depend on the pivot) and its
  standard error from the Hessian; the compositional shift, the mode of `delta_clr` over the reference set
  (all features by default, or the top `--ref_top_frac` by pooled fitted proportion with a floor of
  `--ref_min`, default 30; `pooled_proportion` and the `reference` flag are in the table), and the
  absolute-abundance effect `delta_adj = delta_clr - shift` with Wald `z`, `pvalue`, BH `padj`, the posterior sign probability
  `ppos = Phi(z)` and `padj_lfsr`, BH applied to `2 * min(ppos, 1 - ppos)` (the p-value analogue used for
  the HMC output). With `--laplace_draws S`, draws of `beta` from the Laplace approximation in which the
  shift is recomputed per draw give `post_mean`, `post_sd`, `q025`, `q975`, `ppos_draws`, `lfsr_draws` and
  `padj_lfsr_draws` (BH on the Gaussian tail of `post_mean / post_sd`, so it is not floored at `1/S`), so
  the shift's uncertainty and its covariance with each effect are included. `--seed` fixes the draws.
- `contrast_summary.json`: the shift, the reference-set size, and the shift's spread across draws.
- `nbsr_results.h5` and `nbsr_results.csv`: per-sample log relative-abundance ratios with delta-method
  standard errors and Wald tests, and `covariance.pth`, the per-sample covariance of the ratios across
  features (`--skip_cov` to omit). `--absolute_fc` (recommended) subtracts the shift from the ratios so
  that `log2FC` is the absolute-abundance effect; with the default reference set (all features) this is
  the inference of the paper, the mode over all features subtracted from the log ratios. Without the flag
  the ratios are relative to the composition and `log2FC` of an unchanged feature is minus the shift.

Standard errors come from the Cholesky factor of the negative Hessian; `--recompute_hessian` recomputes it
from the checkpoint instead of reading `hessian.npy`.

## Example

```
nbsr train data/test trt -i 10000 --pivot
nbsr results data/test trt alt null --absolute_fc --laplace_draws 2000
```

`data/test` has 200 features and 20 samples with one two-level covariate `trt` (`null` vs `alt`), generated by
`scripts/generate_data.R`. `scripts/de.R` shows how the outputs are read in R for a differential-expression
analysis. Fits from earlier versions of the package (checkpoints, `disp_model.pth`, `config.json`) are still
read by `results`.

## Feature-wise NB regression

`nbsr.fnb_stats.FeaturewiseNBStats` fits, per feature, `log mu_ij = log s_i + x_i' beta_j` with
`log phi_ij = a_j + b_j log mu_ij + w_i' gamma_j`, all features at once by batched Newton with closed-form
derivatives, and tests contrasts with either the model-based or a sandwich (robust) standard error
(`results(..., robust=True)`). Build a `nbsr.dataset.Dataset` from a counts data frame and metadata with
patsy formulas for the mean and dispersion models, then `FeaturewiseNBStats(dataset).fit()`. It is
experimental and not part of the command line.

## Citation

If you use NBSR, please cite:

Jun S-H, Halushka MK, McCall MN. NBSR: a negative binomial softmax regression model for microRNA-seq data
analysis. *Biostatistics* 27(1): kxag012, 2026. https://doi.org/10.1093/biostatistics/kxag012

Code reproducing the paper's figures: https://github.com/junseonghwan/nbsr-experiments/

# temper 2.0

* Add `path_prediction(n)` to fitted models to sample complete adjusted
  empirical tree paths while preserving their cross-horizon dependence.
* Consolidate the tested forecasting defaults: past 20, latent dimension 5,
  60 epochs, batch size 256,
  patience 61, leaf initialization scale 0.01 and empirical forecasts. These
  replace the earlier defaults; specify the old values to retain old behavior.
* Evaluate forest gates and leaves in batches while retaining the existing
  tree parameters and per-tree stochastic masks. Compute empirical CRPS using
  a sorted linear-memory formula, with a pairwise fallback for exact ties.
  Floating-point evaluation order changes, so fitted forecasts can differ
  from earlier versions even with the same seed.
* Record batch training losses without extracting each batch scalar separately.
* Limit Torch CPU threads during fitting to two and restore the previous setting.

* Add optional forecast median shrinkage, recent-volatility scaling, and
  distribution calibration from matured rolling forecast outcomes.
* Keep `temper()` as the sole exported function.

* Add direct masked-forest input and lagged, training-scaled external predictors.

* Add optional forest leaf initialization scale and training history diagnostics for dispersion experiments.

* Add empirical forecast distributions, path diagnostics and optional scale-normalized loss.
* Add chronological rolling interval calibration and expanded benchmark tools.

* Add level, difference and return transformations, with optional training-period standardization.
* Offer original-scale CRPS for training and early stopping.
* Fill missing observations using past values only and restore the best validation checkpoint.

* Align training targets with the observations immediately following each input window.
* Use the latest observations for forecasting and a chronological validation split.
* Avoid negative head/tail calls on torch tensors for compatibility with torch 0.17.0.

# temper 1.1.1
* Improved CRAN compatibility by making torch-based examples and
  tests run only when the full torch runtime is available.

# temper 1.1.0
* fixed issues with gmix when evaluationg quantiles at extremes (0 and 1)
* fixed issues when future is equal to 1


# temper 1.0.0

* Initial CRAN submission.


#' Temporal Encoder–Masked Probabilistic Ensemble Regressor
#'
#' @description
#' Temper trains and deploys a hybrid forecasting model that couples a temporal auto-encoder (shrinks a sliding window of length `past` into a latent representation of size `latent_dim`) and a masked neural decision forest (an ensemble of `n_trees` soft decision trees of depth `depth`; feature-level dropout is governed by `init_prob` and annealed by a Gumbel–Softmax with parameter `temperature`) and a CRPS loss (Continuous Ranked Probability Score) that blends the probabilistic forecasting error with a reconstruction term (`lambda_rec × MSE`), to yield multi-step probabilistic forecasts and their fan chart. Model weights are optimized with ADAM or other options, optional early stopping.
#'
#' @param ts Numeric vector with enough observations for training and chronological validation. Represents the input time series in levels (not log-returns). Interior and trailing missing values are filled from the last observed value; a leading missing value is not supported.
#'   The caller chooses the training history by the length of this vector;
#'   approximately 600 observations were used in the default configuration
#'   study. A 1,000-observation history may be useful for long horizons.
#' @param future Integer \eqn{\geq 1}. Forecast horizon: the number of steps ahead to predict.
#' @param past Integer \eqn{\geq 1}. Length of the sliding window used to feed the encoder. Default: 20.
#' @param latent_dim Integer \eqn{\geq 1}. Dimensionality of the autoencoder's latent bottleneck. Default: 5.
#' @param n_trees Integer \eqn{\geq 1}. Number of trees in the neural decision forest ensemble. Usually in the range of 30 to 200. Default: 30.
#' @param depth Integer \eqn{\geq 1}. Depth of each decision tree (i.e., number of binary splits). Usually in the range of 4 to 12. Default: 6.
#' @param init_prob Numeric in \eqn{(0, 1)}. Initial probability that each input feature is kept by the feature mask (used for stochastic feature selection). A value of 0 means always dropped; 1 means always included. Default: 0.8.
#' @param temperature Positive numeric. Temperature parameter for the Gumbel–Softmax distribution used during feature masking. Lower values lead to harder (closer to binary) masks; higher values encourage smoother gradients. Default: 0.5.
#' @param n_bases Integer \eqn{\geq 1}. Max numbers of bases for the Gaussian mixture. Default: 10.
#' @param train_rate Numeric in \eqn{(0, 1)}. Approximate proportion of windows allocated to training. Later windows form the validation set used for early stopping, with a gap to prevent training targets extending past the first validation forecast origin. Default: 0.7.
#' @param epochs Positive integer. Maximum number of training epochs. Have a look at the loss plot to decide the right number of epochs. Default: 60.
#' @param optimizer Character string. Optimizer to use for training (adam, adamw, sgd, rprop, rmsprop, adagrad, asgd, adadelta). Default: adam.
#' @param lr Positive numeric. Learning rate for the optimizer. Default: 0.005.
#' @param batch Positive integer. Mini-batch size used during training. Default: 256.
#' @param lambda_rec Non-negative numeric. Weight applied to the reconstruction loss relative to the probabilistic CRPS forecasting loss. Default: 0.3.
#' @param patience Positive integer. Number of consecutive epochs without improvement on the validation CRPS before early stopping is triggered. Default: 61, so the default 60-epoch fit completes all epochs.
#' @param verbose Logical. If \code{TRUE}, prints CRPS values for each epoch during training. Default: TRUE.
#' @param alpha Numeric in \eqn{(0, 1)}. Confidence level used to define the predictive interval band width in the output fan chart. Default: 0.1.
#' @param dates Optional \code{Date} vector of the same length as ts. If supplied, fan chart x-axes use calendar dates; otherwise, integer time indices are used. Default: NULL.
#' @param seed Optional integer. Used to seed both R and Torch random number generators for reproducibility. Default: 42.
#' @param transform One of \code{"returns"} (default), \code{"differences"}, or \code{"levels"}. Returns require all lagged values to be nonzero.
#' @param standardize Logical; center and scale transformed observations using the training period only. Default: FALSE for compatibility.
#' @param loss_scale Either \code{"transformed"} (default) or \code{"original"}. The latter computes ensemble CRPS on projected levels at each horizon. Reconstruction remains on the model input scale, so \code{lambda_rec} may need retuning.
#'
#' @param distribution Forecast distribution: \code{"empirical"} (default)
#'   for the un-smoothed forest ensemble, or \code{"mixture"}. The empirical
#'   distribution has no density, so its \code{dfun} returns missing values.
#' @param normalize_loss If TRUE, normalize forecasting CRPS and reconstruction
#'   MSE by scales estimated from the training period. Defaults to FALSE.
#' @param diagnostics If TRUE, attach the transformed and projected ensemble
#'   paths and training scales as a \code{diagnostics} attribute on the result.
#'   Transformed paths are raw model output; projected paths include post-fit
#'   shrinkage, volatility scaling and any available calibration.
#' @param leaf_init_scale Non-negative standard deviation of initial forest leaf values on the model output scale. Default: 0.01.
#' @param encoder Either \code{"autoencoder"} (default) or \code{"direct"},
#'   which sends flattened lag windows directly to the masked forest and omits
#'   reconstruction loss. \code{latent_dim} is unused in direct mode.
#' @param predictors Optional numeric matrix or numeric data frame with one row
#'   per observation of \code{ts}, in the same chronological order. Each row
#'   must contain only values available at that time. The most recent \code{past}
#'   predictor values are used; future predictor values are never required.
#'   Columns are standardized using the training input period only. With the
#'   autoencoder, predictor windows and target windows are reconstructed together.
#' @param shrinkage Number between 0 and 1. Shrinks each forecast median toward
#'   the latest observation while preserving its distribution's deviations from
#'   the median. One retains the original forecast; zero uses the latest value.
#'   Select this value using earlier, matured forecast errors, not future data.
#' @param volatility_window Optional integer of at least two. If supplied, scale
#'   forecast deviations from the median by recent return volatility divided by
#'   full-history return volatility, bounded to [0.5, 2]. The series must have
#'   nonzero lagged values. NULL disables the adjustment.
#' @param calibration_history Optional data frame of previous forecasts with
#'   columns origin, horizon, actual, median, lower and upper. Origins must index
#'   the same complete series as calibration_origin. Bounds must use this call's
#'   alpha and the same model, shrinkage and volatility settings, before
#'   calibration. Only matured outcomes are used. If supplied,
#'   calibration_origin must also be supplied. The chosen multiplier rescales
#'   the entire marginal distribution around its median, and may be zero.
#'   Coverage is empirical and not guaranteed for dependent data.
#' @param calibration_origin Index of the latest available observation in the
#'   complete series; required when calibration_history is supplied.
#' @param calibration_window Maximum number of matured forecasts per horizon.
#' @param calibration_min Minimum number of matured forecasts required for an
#'   interval adjustment. More may be needed for the requested tail probability.
#' @details During fitting, Torch CPU threads are limited to at most two and
#'   the previous thread setting is restored when the function exits.
#' @return A named list with five components
#' \describe{
#'   \item{`loss`}{A ggplot in which training and validation CRPS are plotted against epoch number, useful for diagnosing over-/under-fitting.}
#'   \item{`pred_funs`}{A length-`future` list. Each element contains density,
#'   cumulative distribution, quantile and random sampling functions named
#'   `dfun`, `pfun`, `qfun` and `rfun`.}
#'   \item{`plot`}{A ggplot object showing the historical series, median forecast and predictive interval. A print-ready fan chart.}
#'   \item{`time_log`}{An object measuring the wall-clock training time.}
#'   \item{`path_prediction`}{A function of \code{n} returning an \code{n} by
#'   \code{future} matrix of forecast paths on the original series scale.
#'   Rows sample complete forest-tree paths uniformly with replacement;
#'   columns \code{t1}, \code{t2}, etc. are forecast horizons. The paths
#'   include shrinkage, volatility and calibration adjustments. They come
#'   from a finite ensemble of at most \code{n_trees} distinct paths, so
#'   repeated paths are possible. Use \code{set.seed()} before calling for
#'   reproducible sampling. For \code{distribution = "mixture"}, the paths
#'   are the underlying adjusted empirical tree paths, not samples from the
#'   separately smoothed marginal distributions; the latter do not define a
#'   joint distribution across horizons.}
#' }
#'
#'
#' @examples
#'
#'.has_working_torch <- function() {
#'   if (!requireNamespace("torch", quietly = TRUE) || !torch::torch_is_installed()) return(FALSE)
#'   tryCatch({
#'     torch::torch_tensor(1)$item()
#'     TRUE
#'   }, error = function(e) FALSE)
#' }
#'
#' if (.has_working_torch()) {
#'
#' set.seed(2025)
#' ts <- 100 + cumsum(rnorm(80))    # synthetic price series
#' fit <- temper(ts, future = 3, past = 10, latent_dim = 3,
#'               n_trees = 2, depth = 2, epochs = 1, verbose = FALSE)
#'
#' # 80 % predictive interval for the 3-step-ahead forecast
#' qfun <- fit$pred_funs$t3$qfun
#' pred_interval_80 <- qfun(c(0.1, 0.9))
#' set.seed(1)
#' paths <- fit$path_prediction(10) # 10 complete three-step paths
#'
#' # Visual diagnostics
#' print(fit$plot)
#' print(fit$loss)
#' }
#'
#' @import torch ggplot2 purrr
#' @importFrom stats  quantile runif dunif punif qunif bw.nrd0 bw.nrd dnorm approxfun fft median sd rt coef pnorm rnorm splinefun kmeans
#' @importFrom imputeTS  na_kalman
#' @importFrom scales  number
#' @importFrom lubridate  seconds_to_period period
#' @importFrom utils  tail head
#'
#' @export
temper <- function(ts, future, past = 20, latent_dim = 5, n_trees = 30, depth = 6,
                   init_prob = 0.8, temperature = 0.5, n_bases = 10,
                   train_rate = 0.7, epochs = 60, optimizer = "adam", lr = 0.005, batch = 256,
                   lambda_rec = 0.3, patience = 61, verbose = TRUE,
                   alpha = 0.1, dates = NULL, seed = 42,
                   transform = c("returns", "differences", "levels"), standardize = FALSE,
                   loss_scale = c("transformed", "original"),
                   distribution = c("empirical", "mixture"),
                   normalize_loss = FALSE, diagnostics = FALSE, leaf_init_scale = 0.01,
                   encoder = c("autoencoder", "direct"), predictors = NULL,
                   shrinkage = 1, volatility_window = NULL,
                   calibration_history = NULL, calibration_origin = NULL,
                   calibration_window = 100L, calibration_min = 20L)
{
  start <- Sys.time()
  old_threads <- torch::torch_get_num_threads()
  if (old_threads > 2L) {
    torch::torch_set_num_threads(2L)
    on.exit(torch::torch_set_num_threads(old_threads), add = TRUE)
  }

  set.seed(seed)
  torch_manual_seed(seed)

  transform <- match.arg(transform)
  loss_scale <- match.arg(loss_scale)
  distribution <- match.arg(distribution)
  encoder <- match.arg(encoder)
  if (!is.logical(normalize_loss) || length(normalize_loss) != 1L || is.na(normalize_loss) ||
      !is.logical(diagnostics) || length(diagnostics) != 1L || is.na(diagnostics))
    stop("normalize_loss and diagnostics must be TRUE or FALSE")
  if (!is.numeric(leaf_init_scale) || length(leaf_init_scale) != 1L || !is.finite(leaf_init_scale) || leaf_init_scale < 0)
    stop("leaf_init_scale must be a non-negative finite number")
  if (!is.numeric(shrinkage) || length(shrinkage) != 1L || !is.finite(shrinkage) || shrinkage < 0 || shrinkage > 1)
    stop("shrinkage must be a number between 0 and 1")
  if (!is.null(volatility_window) && (!is.numeric(volatility_window) || length(volatility_window) != 1L ||
      !is.finite(volatility_window) || volatility_window < 2 || volatility_window != floor(volatility_window)))
    stop("volatility_window must be NULL or an integer of at least two")
  if (!is.numeric(ts) || !is.null(dim(ts)) || length(ts) < 2L || any(is.infinite(ts)))
    stop("ts must be a numeric vector with at least two observations and no infinite values")
  if (length(standardize) != 1L || is.na(standardize) || !is.logical(standardize))
    stop("standardize must be TRUE or FALSE")
  if (is.na(ts[1L])) stop("ts cannot start with a missing value")
  if (anyNA(ts)) {
    for (i in seq.int(2L, length(ts))) if (is.na(ts[i])) ts[i] <- ts[i - 1L]
  }
  volatility_factor <- if (is.null(volatility_window)) 1 else recent_volatility_factor(ts, volatility_window)
  if (!is.null(calibration_history)) validate_calibration_history(calibration_history, calibration_origin,
                                                                  alpha, calibration_window, calibration_min)
  if (!is.null(calibration_history) && calibration_origin < length(ts))
    stop("calibration_origin cannot be smaller than the supplied series length")
  transformed <- transform_series(ts, transform)
  windows <- make_forecast_windows(transformed, past, future, train_rate)
  # The last training target is the final observation used to estimate scaling.
  train_end <- max(windows$train_idx) + past + future - 1L
  center <- if (standardize) mean(transformed[seq_len(train_end)]) else 0
  scale <- if (standardize) sd(transformed[seq_len(train_end)]) else 1
  if (!is.finite(scale) || scale == 0) scale <- 1
  input_values <- (windows$x - center) / scale
  latest_input <- (windows$new_x - center) / scale
  predictor_info <- NULL
  if (!is.null(predictors)) {
    predictor_info <- make_predictor_windows(predictors, length(ts), past,
      nrow(windows$x), max(windows$train_idx), transform != "levels")
    input_values <- cbind(input_values, predictor_info$x)
    latest_input <- cbind(latest_input, predictor_info$new_x)
  }
  train_input <- input_values[windows$train_idx, , drop = FALSE]
  rec_scale <- sd(as.numeric(train_input))
  if (!is.finite(rec_scale) || rec_scale < 1e-8) rec_scale <- 1
  # Original-level loss is scaled by training-period one-step changes.
  loss_reference <- if (loss_scale == "original") diff(ts[seq_len(train_end + (transform != "levels"))]) else
    (transformed[seq_len(train_end)] - center) / scale
  forecast_scale <- sd(loss_reference)
  if (!is.finite(forecast_scale) || forecast_scale < 1e-8) forecast_scale <- 1
  if (!normalize_loss) { rec_scale <- 1; forecast_scale <- 1 }
  x <- torch_tensor(input_values)
  y <- torch_tensor((windows$y - center) / scale)
  new_x <- torch_tensor(latest_input)

  model <- forecasting_model(seq_len = ncol(input_values),
                             latent_dim = latent_dim,
                             n_trees    = n_trees,
                             depth      = depth,
                             out_dim    = future,
                             temperature,
                             init_prob, leaf_init_scale, encoder)

  train_idx <- windows$train_idx
  val_idx <- windows$val_idx

  anchors <- ts[seq_len(nrow(windows$x)) + past - 1L + (transform != "levels")]
  trained <- train_model(model, x[train_idx,,drop=FALSE], y[train_idx,,drop=FALSE],
                         epochs, lr, batch, lambda_rec, patience, x[val_idx,,drop=FALSE], y[val_idx,,drop=FALSE], optimizer, verbose,
                         anchors = anchors[train_idx], val_anchors = anchors[val_idx],
                         transform = transform, center = center, scale = scale, loss_scale = loss_scale,
                         forecast_scale = forecast_scale, rec_scale = rec_scale)

  model <- trained$model
  loss_plot <- trained$loss_plot

  model$eval()
  with_no_grad({ y_hat <- model(new_x) })
  # The forest output has shape 1 x horizon x trees, including singleton dimensions.
  raw_preds <- matrix(as.array(y_hat$pred$to(device = "cpu")), nrow = future,
                      ncol = n_trees)
  raw_preds <- raw_preds * scale + center
  proj_space <- project_forecasts(raw_preds, tail(ts, 1), transform)

  pred_funs <- lapply(seq_len(future), function(h) {
    if (distribution == "empirical") empirical_forecast(proj_space[, h])
    else gmix(proj_space[, h], K_max = n_bases, seed = seed)
  })
  names(pred_funs) <- paste0("t", 1:future)

  adjustments <- vector("list", future)
  for (h in seq_len(future)) {
    center_h <- pred_funs[[h]]$qfun(.5)
    new_center <- tail(ts, 1) + shrinkage * (center_h - tail(ts, 1))
    multiplier <- volatility_factor
    calibrated <- list(n = 0L, multiplier = NA_real_)
    if (!is.null(calibration_history)) {
      d <- affine_forecast(pred_funs[[h]], center_h, new_center, multiplier)
      calibrated <- calibration_for_forecast(calibration_history, calibration_origin, h, d,
                                             alpha, calibration_window, calibration_min)
      if (!is.na(calibrated$multiplier)) multiplier <- multiplier * calibrated$multiplier
    }
    if (shrinkage != 1 || multiplier != 1) {
      pred_funs[[h]] <- affine_forecast(pred_funs[[h]], center_h, new_center, multiplier)
      proj_space[, h] <- new_center + multiplier * (proj_space[, h] - center_h)
    }
    adjustments[[h]] <- c(list(original_median = center_h, median = new_center,
                                volatility_factor = volatility_factor), calibrated)
  }
  names(adjustments) <- names(pred_funs)

  plot <- plot_graph(ts, pred_funs, alpha = alpha, dates = dates)
  end <- Sys.time()
  time_log <- seconds_to_period(round(difftime(end, start, units = "secs"), 0))

  out <- list(loss = loss_plot, pred_funs = pred_funs, plot = plot, time_log = time_log,
              path_prediction = make_path_sampler(proj_space))
  if (diagnostics) attr(out, "diagnostics") <- list(
    transformed_paths = t(raw_preds), projected_paths = proj_space,
    last_observation = tail(ts, 1),
    transform = transform, distribution = distribution, center = center,
    scale = scale, forecast_scale = forecast_scale, reconstruction_scale = rec_scale,
    train_end = train_end, history = trained$history, encoder = encoder,
    predictor_center = if (is.null(predictor_info)) NULL else predictor_info$center,
    predictor_scale = if (is.null(predictor_info)) NULL else predictor_info$scale,
    adjustments = adjustments)

  return(out)
}


# ---------------------------------------------------------------------------
# Everything below is INTERNAL
# ---------------------------------------------------------------------------

# Keep only the projected ensemble in the closure, not the fitted Torch model.
make_path_sampler <- function(paths) {
  force(paths)
  colnames(paths) <- paste0("t", seq_len(ncol(paths)))
  function(n) {
    if (!is.numeric(n) || length(n) != 1L || is.na(n) || !is.finite(n) ||
        n < 0 || n != floor(n) || n > .Machine$integer.max)
      stop("n must be a non-negative integer")
    paths[sample.int(nrow(paths), n, replace = TRUE), , drop = FALSE]
  }
}

transform_series <- function(x, transform) {
  if (transform == "levels") return(x)
  if (transform == "differences") return(diff(x))
  if (any(head(x, -1L) == 0))
    stop("returns cannot be computed when a lagged value is zero; use differences or levels")
  result <- diff(x) / head(x, -1L)
  if (any(!is.finite(result))) stop("returns contain non-finite values; use differences or levels")
  result
}

# Rows are horizons and columns are ensemble paths; return trees x horizons.
project_forecasts <- function(pred, last, transform) {
  out <- apply(pred, 2L, function(path) switch(transform,
    levels = path,
    differences = last + cumsum(path),
    returns = last * cumprod(1 + path)))
  t(matrix(out, nrow = nrow(pred), ncol = ncol(pred)))
}

# Construct consecutive input/target windows and a genuinely future holdout.
make_forecast_windows <- function(x, past, future, train_rate) {
  if (length(past) != 1L || !is.finite(past) || past < 1 || past != as.integer(past) ||
      length(future) != 1L || !is.finite(future) || future < 1 || future != as.integer(future))
    stop("past and future must be positive integers")
  if (length(train_rate) != 1L || !is.finite(train_rate) || train_rate <= 0 || train_rate >= 1)
    stop("train_rate must be between 0 and 1")
  n_windows <- length(x) - past - future + 1L
  if (n_windows < future + 1L)
    stop("series is too short for training and chronological validation; need at least past + 2 * future + 1 observations")
  starts <- seq_len(n_windows)
  inputs <- matrix(x[outer(starts, seq_len(past) - 1L, "+")], nrow = n_windows)
  targets <- matrix(x[outer(starts, past + seq_len(future) - 1L, "+")], nrow = n_windows)
  n_train <- min(max(1L, floor(n_windows * train_rate)), n_windows - future)
  list(x = inputs, y = targets,
       new_x = matrix(tail(x, past), nrow = 1L),
       train_idx = seq_len(n_train),
       val_idx = seq.int(n_train + future, n_windows))
}

# Predictor rows align with transformed observations. Scaling uses only values
# available in the input of the last training window, never validation targets.
make_predictor_windows <- function(predictors, n_obs, past, n_windows, last_train, offset) {
  if (is.data.frame(predictors)) {
    if (!all(vapply(predictors, is.numeric, logical(1)))) stop("predictors must be numeric")
    predictors <- as.matrix(predictors)
  }
  if (!is.matrix(predictors) || !is.numeric(predictors) || nrow(predictors) != n_obs ||
      ncol(predictors) < 1L || any(!is.finite(predictors)))
    stop("predictors must be a finite numeric matrix with one row per ts observation")
  train_last_row <- last_train + past - 1L + as.integer(offset)
  training <- predictors[seq_len(train_last_row), , drop = FALSE]
  center <- colMeans(training)
  scales <- apply(training, 2L, sd)
  scales[!is.finite(scales) | scales == 0] <- 1
  normalized <- sweep(sweep(predictors, 2L, center, "-"), 2L, scales, "/")
  starts <- seq_len(n_windows) + as.integer(offset)
  indices <- outer(starts, seq_len(past) - 1L, "+")
  columns <- lapply(seq_len(ncol(normalized)), function(j)
    matrix(normalized[indices, j], nrow = n_windows, ncol = past))
  latest <- lapply(seq_len(ncol(normalized)), function(j)
    matrix(tail(normalized[, j], past), nrow = 1L))
  list(x = do.call(cbind, columns), new_x = do.call(cbind, latest),
       center = center, scale = scales, train_last_row = train_last_row)
}

#' @keywords internal
mtry_mask <- nn_module(
  "mtry_mask",
  initialize = function(input_dim, init_prob = 0.8, temperature = 0.5) {
    self$log_alpha <- nn_parameter(
      torch_full(input_dim, log(init_prob / (1 - init_prob))))
    self$tau <- temperature
  },
  forward = function(x, hard = FALSE) {
    if (self$training) {
      u      <- torch_rand_like(x)
      gumbel <- -torch_log(-torch_log(u))
      m_soft <- torch_sigmoid((self$log_alpha + gumbel) / self$tau)
      return(x * m_soft)
    } else {
      m_det <- (self$log_alpha > 0)$to(dtype = x$dtype)
      if (hard) m_det <- m_det$detach()
      return(x * m_det)
    }
  }
)

#' @keywords internal
sdtree_module <- nn_module(
  "sdtree_module",

  initialize = function(input_dim, depth = 3, out_dim,
                        temperature = 0.5, init_prob = 0.8, leaf_init_scale = 1) {

    self$mask_layer <- mtry_mask(input_dim, init_prob, temperature)

    self$depth      <- depth
    self$n_internal <- 2^depth - 1
    self$n_leaf     <- 2^depth

    self$gate_layer <- nn_linear(input_dim, self$n_internal)
    self$leaf       <- nn_parameter(torch_randn(self$n_leaf, out_dim) * leaf_init_scale)
  },

  .path_probs = function(p) {
    b <- p$size(1); prob <- torch_ones(b, 1, device = p$device); idx <- 1
    for (d in seq_len(self$depth)) {
      n_lvl <- 2^(d - 1); p_lvl <- p[ , idx:(idx + n_lvl - 1) ]
      prob  <- torch_cat(list(prob * p_lvl, prob * (1 - p_lvl)), dim = 2)
      idx   <- idx + n_lvl
    }
    prob
  },

  forward = function(x) {
    x_masked  <- self$mask_layer(x)                  # ← feature selection
    gate_p    <- self$gate_layer(x_masked)$sigmoid()
    leaf_prob <- self$.path_probs(gate_p)
    leaf_prob$matmul(self$leaf)                      # (batch × out_dim)
  }
)


#' @keywords internal
neural_decision_forest <- nn_module(
  "neural_decision_forest",

  initialize = function(n_trees, input_dim, depth = 3, out_dim,
                        temperature = 0.5, init_prob = 0.8, leaf_init_scale = 1) {
    self$trees <- nn_module_list(lapply(seq_len(n_trees), function(i)
      sdtree_module(input_dim, depth, out_dim,
                    temperature, init_prob, leaf_init_scale)))
  },

  forward = function(x) {
    # Keep the original per-tree parameters and mask calls.  In training the
    # calls consume random numbers in the same order as the scalar forest.
    masked <- torch_stack(lapply(self$trees, function(t) t$mask_layer(x)), dim = 1)
    weight <- torch_stack(lapply(self$trees, function(t) t$gate_layer$weight$t()), dim = 1)
    bias <- torch_stack(lapply(self$trees, function(t) t$gate_layer$bias), dim = 1)$unsqueeze(2)
    leaf <- torch_stack(lapply(self$trees, function(t) t$leaf), dim = 1)
    p <- (torch_bmm(masked, weight) + bias)$sigmoid()
    prob <- torch_ones(c(length(self$trees), x$size(1), 1), dtype = x$dtype, device = x$device)
    idx <- 1L
    for (d in seq_len(self$trees[[1]]$depth)) {
      n_lvl <- 2^(d - 1L)
      p_lvl <- p[, , idx:(idx + n_lvl - 1L), drop = FALSE]
      prob <- torch_cat(list(prob * p_lvl, prob * (1 - p_lvl)), dim = 3)
      idx <- idx + n_lvl
    }
    torch_bmm(prob, leaf)$permute(c(2, 3, 1))
  }
)

#' @keywords internal
autoencoder <- nn_module(
  "autoencoder",

  initialize = function(seq_len, latent_dim, hidden_dim = NULL)
  {

    if (is.null(hidden_dim))
      hidden_dim <- max(64, latent_dim * 2)

    self$seq_len  <- seq_len

    self$encoder <- nn_sequential(
      nn_linear(seq_len, hidden_dim),
      nn_relu(),
      nn_linear(hidden_dim, latent_dim)
    )

    self$decoder <- nn_sequential(
      nn_linear(latent_dim, hidden_dim),
      nn_relu(),
      nn_linear(hidden_dim, seq_len)
    )
  },

  forward = function(x) {
    z       <- self$encoder(x)
    rec     <- self$decoder(z)
    list(latent = z, recon = rec)
  }
)


#' @keywords internal
forecasting_model <- nn_module(
  "forecasting_model",

  initialize = function(seq_len,
                        latent_dim,
                        n_trees,
                        depth,
                        out_dim,
                        temperature,
                        init_prob,
                        leaf_init_scale = 1, encoder = "autoencoder") {

    self$encoder_type <- encoder
    if (encoder == "autoencoder") self$ae <- autoencoder(seq_len, latent_dim)
    self$forest  <- neural_decision_forest(n_trees     = n_trees,
                                           input_dim   = if (encoder == "direct") seq_len else latent_dim,
                                           depth       = depth,
                                           out_dim     = out_dim,
                                           temperature = temperature,
                                           init_prob   = init_prob,
                                           leaf_init_scale = leaf_init_scale)
  },

  forward = function(x) {                               # x: B × L × F
    if (self$encoder_type == "direct") {
      return(list(pred = self$forest(x), recon = NULL))
    }
    ae_out <- self$ae(x)
    pred <- self$forest(ae_out$latent)
    list(pred = pred, recon = ae_out$recon)
  }
)

#' @keywords internal
nnf_crps_ensemble <- function(pred, target) {

  if (!inherits(target, "torch_tensor"))
    target <- torch_tensor(target)

  target <- target$unsqueeze(3)$to(dtype = pred$dtype, device = pred$device)

  m <- pred$size(3)                                 # n_trees (ensemble size)

  # 1) mean |y − x_i|
  term1 <- torch_abs(pred - target)$mean(dim = 3)    # (B × D)

  # For sorted x, half the mean pairwise distance is
  # sum((2*i-m-1)*x[i])/m^2. Average coefficients for tied values so the
  # gradient matches abs(x_i-x_j), whose derivative is zero at a tie.
  # R torch converts sort indices to one-based values in place. Sorting a
  # detached tensor avoids modifying indices saved by sort's backward pass;
  # gather then propagates gradients to the original predictions.
  order <- torch_sort(pred$detach(), dim = 3)[[2]]
  sorted <- torch_gather(pred, dim = 3, index = order)
  ranks <- torch_arange(1, m, dtype = pred$dtype, device = pred$device)
  coeff <- (2 * ranks - m - 1) / (m * m)
  # In the uncommon tied case use the original pairwise expression to retain
  # its zero subgradient at equal values.
  if (m > 1L) {
    equal <- sorted[, , 2:m, drop = FALSE] == sorted[, , 1:(m-1L), drop = FALSE]
    if (as.logical(equal$any()$item())) {
      # Ties are uncommon; retain the exact pairwise subgradient for them.
      diff <- torch_abs(pred$unsqueeze(4) - pred$unsqueeze(3))
      return((term1 - 0.5 * diff$mean(dim = c(3, 4)))$mean())
    }
  }
  crps <- term1 - (sorted * coeff)$sum(dim = 3)
  crps$mean()                                      # scalar
}

# CRPS can be computed either on model outputs or on projected level paths.
forecast_crps <- function(pred, target, anchors, transform, center, scale, loss_scale) {
  target <- target$to(dtype = pred$dtype, device = pred$device)
  if (loss_scale == "original") {
    pred <- pred * scale + center
    target <- target * scale + center
    if (transform != "levels") {
      anchor <- torch_tensor(anchors, dtype = pred$dtype, device = pred$device)$unsqueeze(2)
      if (transform == "differences") {
        pred <- pred$cumsum(dim = 2) + anchor$unsqueeze(3)
        target <- target$cumsum(dim = 2) + anchor
      } else {
        pred <- (pred + 1)$cumprod(dim = 2) * anchor$unsqueeze(3)
        target <- (target + 1)$cumprod(dim = 2) * anchor
      }
    }
  }
  nnf_crps_ensemble(pred, target)
}

#' @keywords internal
plot_graph <- function(ts, pred_funs, alpha = 0.05, dates = NULL, line_size = 1.3, label_size = 11,
                       forcat_band = "seagreen2", forcat_line = "seagreen4", hist_line = "gray43",
                       label_x = "Horizon", label_y= "Forecasted Var", date_format = "%b-%Y")
{
  preds <- Reduce(rbind, map(pred_funs, ~ quantile(.x$rfun(1000), probs = c(alpha, 0.5, (1-alpha)))))
  if(length(pred_funs)==1){preds <- matrix(preds, nrow = 1)}
  colnames(preds) <- c("lower", "median", "upper")
  future <- nrow(preds)

  if(is.null(dates)){x_hist <- seq_along(ts)} else {x_hist <- as.Date(as.character(dates))}
  if(is.null(dates)){x_forcat <- length(ts) + 1:nrow(preds)} else {x_forcat <- as.Date(as.character(tail(dates, 1)))+ 1:future}

  forecast_data <- data.frame(x_forcat = x_forcat, preds)
  historical_data <- data.frame(x_all = c(x_hist, x_forcat), y_all = c(ts = ts, pred = preds[, "median"]))

  plot <- ggplot()+ geom_line(data = historical_data, aes(x = .data$x_all, y = .data$y_all), color = hist_line, linewidth = line_size)
  plot <- plot + geom_ribbon(data = forecast_data, aes(x = x_forcat, ymin = .data$lower, ymax = .data$upper), alpha = 0.3, fill = forcat_band)
  plot <- plot + geom_line(data = forecast_data, aes(x = x_forcat, y = median), color = forcat_line, linewidth = line_size)
  if(!is.null(dates)){plot <- plot + scale_x_date(name = paste0("\n", label_x), date_labels = date_format)}
  if(is.null(dates)){plot <- plot + scale_x_continuous(name = paste0("\n", label_x))}
  plot <- plot + scale_y_continuous(name = paste0(label_y, "\n"), labels = number)
  plot <- plot + ylab(label_y) + theme_bw()
  plot <- plot + theme(axis.text=element_text(size=label_size), axis.title=element_text(size=label_size + 2))

  return(plot)
}

#' @keywords internal
dts <- function(ts, lag = 1)
{
  scaled_ts <- tail(ts, -lag)/head(ts, -lag)-1
  scaled_ts[!is.finite(scaled_ts)] <- NA
  if(anyNA(ts)){scaled_ts <- na_kalman(scaled_ts)}
  return(scaled_ts)
}


#' @keywords internal
smart_reframer <- function(ts, seq_len, stride)
{
  n_length <- length(ts)
  if(seq_len > n_length | stride > n_length){stop("vector too short for sequence length or stride")}
  if(n_length%%seq_len > 0){ts <- tail(ts, - (n_length%%seq_len))}
  n_length <- length(ts)
  idx <- seq(from = 1, to = (n_length - seq_len + 1), by = 1)
  reframed <- t(sapply(idx, function(x) ts[x:(x+seq_len-1)]))
  if(seq_len == 1){reframed <- t(reframed)}
  idx <- rev(seq(nrow(reframed), 1, - stride))
  reframed <- reframed[idx,,drop = FALSE]
  colnames(reframed) <- paste0("t", 1:seq_len)
  return(reframed)
}

# Unsmoothed finite ensemble distribution; no Lebesgue density exists.
empirical_forecast <- function(x) {
  stopifnot(is.numeric(x), length(x) > 0L, all(is.finite(x)))
  list(rfun = function(n) x[sample.int(length(x), n, replace = TRUE)],
       dfun = function(z) rep(NA_real_, length(z)),
       pfun = function(z) vapply(z, function(value) mean(x <= value), numeric(1)),
       qfun = function(p) as.numeric(stats::quantile(x, p, type = 1, names = FALSE)))
}

#' @keywords internal
gmix <- function(x,
                 K_max = 10,     # upper bound on clusters
                 seed   = 1,     # k-means reproducibility
                 ...) {          # extra args to kmeans()
  stopifnot(is.numeric(x), is.vector(x))
  n <- length(x)

  K_pos <- length(unique(x))
  K_eff <- min(K_max, K_pos)

  if (K_eff < K_max) warning("Reduced k from ", K_max, " to ", K_eff,
                             " because of only ", K_pos, " distinct points.")

  ## -------------------------------------------------------------- ##
  ## 1.  Compute WSS for k = 1 ... K_max ----------------------------- ##
  ## -------------------------------------------------------------- ##
  wss <- numeric(K_eff)
  set.seed(seed)
  for (k in 1:K_eff) {
    wss[k] <- kmeans(x, centers = k, ...)$tot.withinss
  }

  ## -------------------------------------------------------------- ##
  ## 2.  Detect the elbow (max curvature) ------------------------- ##
  ## ----------- --------------------------------------------------- ##
  # First & second finite differences: deltaWSS(k) = WSS(k-1) - WSS(k)
  d1  <- -diff(wss)                  # length K_eff-1
  d2  <- diff(d1)                    # length K_eff-2
  k_hat <- which.max(d2) + 1L        # add 1 because d2 starts at k = 3

  ## Fallback if curvature is flat (rare): default to 2 clusters
  if (length(k_hat) == 0 || is.na(k_hat) || k_hat < 2) k_hat <- 2

  ## -------------------------------------------------------------- ##
  ## 3.  Final k-means with k = k^ -------------------------------- ##
  ## -------------------------------------------------------------- ##
  set.seed(seed)
  km <- kmeans(x, centers = k_hat, ...)

  clusters <- km$cluster
  centers  <- as.numeric(km$centers)
  sizes    <- km$size
  weights  <- sizes / n

  # Component SDs (protect 1-point clusters with a small positive value)
  sigmas <- vapply(split(x, clusters), function(v)
    if (length(v) > 1) sd(v) else 1e-8, numeric(1))

  ## -------------------------------------------------------------- ##
  ## 4.  Mixture helpers ------------------------------------------ ##
  ## -------------------------------------------------------------- ##
  pdf_fun <- function(z)
    vapply(z, \(zz) sum(weights * dnorm(zz, centers, sigmas)), numeric(1))

  cdf_fun <- function(z)
    vapply(z, \(zz) sum(weights * pnorm(zz, centers, sigmas)), numeric(1))

  ## --- 1.  Build a grid that covers the tails -----------------------
  grid_n   <- 2000                               # resolution (tweak if needed)
  tail_pad <- 6 * max(sigmas)                    # same padding idea as before
  x_grid   <- seq(min(x) - tail_pad,
                  max(x) + tail_pad,
                  length.out = grid_n)

  cdf_grid <- cdf_fun(x_grid)

  ## Remove duplicates (can happen in flat tails) ---------------------
  ix <- !duplicated(cdf_grid)
  cdf_u <- cdf_grid[ix]
  x_u   <- x_grid[ix]

  ## --- 2.  Monotone Hermite spline: probability -> quantile --------
  q_spline <- splinefun(cdf_u, x_u, method = "monoH.FC")

  ## --- 3.  Final inverse-CDF ---------------------------------------
  icdf_fun <- function(p) {
    stopifnot(all(p >= 0 & p <= 1))

    ## exact edges
    p[p == 0] <- min(cdf_u)
    p[p == 1] <- max(cdf_u)

    ## for probabilities outside the pre-computed range
    p[p < min(cdf_u)] <- min(cdf_u)
    p[p > max(cdf_u)] <- max(cdf_u)

    q_spline(p)
  }

  sampler_fun <- function(n) {
    g <- sample(seq_along(weights), n, TRUE, prob = weights)
    rnorm(n, centers[g], sigmas[g])
  }

  pred_funs <- list(rfun = sampler_fun, dfun = pdf_fun, pfun = cdf_fun, qfun = icdf_fun)

  attr(pred_funs, "kmeans") <- km
  attr(pred_funs, "weights") <- weights
  attr(pred_funs, "centers") <- centers
  attr(pred_funs, "sigmas") <- sigmas
  attr(pred_funs, "wss") <- wss
  attr(pred_funs, "k_hat") <- k_hat

  return(pred_funs)
}


#' @keywords internal
train_model <- function(model,
                        x, y,                     # training tensors
                        epochs      = 150,
                        lr          = 1e-3,
                        batch       = 32,
                        lambda_rec  = 0.3,
                        patience    = 15,
                        val_x       = NULL,       # optional validation
                        val_y       = NULL,
                        optimizer = c("adam", "adamw", "sgd", "rprop", "rmsprop", "adagrad", "asgd", "adadelta"),
                        verbose     = TRUE, anchors = NULL, val_anchors = NULL,
                        transform = "returns", center = 0, scale = 1,
                        loss_scale = "transformed", forecast_scale = 1, rec_scale = 1) {

  optimizer <- match.arg(optimizer)

  opt <- switch(
    optimizer,
    adam    = optim_adam(model$parameters, lr = lr),
    adamw   = optim_adamw(model$parameters, lr = lr),
    adadelta  = optim_adadelta(model$parameters, lr = lr),
    adagrad = optim_adagrad(model$parameters, lr = lr),
    asgd = optim_asgd(model$parameters, lr = lr),
    sgd     = optim_sgd(model$parameters, lr = lr),  # plain SGD
    rprop   = optim_rprop(model$parameters, lr = lr),
    rmsprop = optim_rmsprop(model$parameters, lr = lr)
  )

  n   <- x$size(1)

  best_state <- NULL
  best_val   <- Inf
  no_imp     <- 0

  train_hist <- numeric(0)
  val_hist   <- numeric(0)


  for (e in 1:epochs) {

    # ---- TRAIN --------------------------------------------------------
    model$train()
    batch_crps <- c()

    for (idx in split(sample.int(n), ceiling(seq_len(n)/batch))) {
      xb <- x[idx,,drop=FALSE]; yb <- y[idx,,drop=FALSE]

      opt$zero_grad()
      out <- model(xb)

      loss_f <- forecast_crps(out$pred, yb, anchors[idx], transform, center, scale, loss_scale)
      loss <- loss_f / forecast_scale
      if (!is.null(out$recon) && lambda_rec != 0) {
        loss_rec <- nnf_mse_loss(out$recon, xb$to(dtype = out$recon$dtype))
        loss <- loss + lambda_rec * loss_rec / rec_scale^2
      }

      loss$backward(); opt$step()
      batch_crps[[length(batch_crps) + 1L]] <- loss_f$detach()
    }

    train_epoch <- torch_stack(batch_crps)$mean()$item()
    train_hist  <- c(train_hist, train_epoch)

    # ---- VALIDATION ---------------------------------------------------
    if (!is.null(val_x) && !is.null(val_y)) {
      model$eval()
      with_no_grad({
        val_pred <- model$forward(val_x)
        val_epoch <- forecast_crps(val_pred$pred, val_y, val_anchors, transform, center, scale, loss_scale)$item()
      })
      val_hist <- c(val_hist, val_epoch)

      metric <- val_epoch
    } else {
      metric <- train_epoch            # no validation set
    }

    if (verbose) {
      if(e%%10==0){
        msg <- sprintf("epoch %3d  train %.6f", e, train_epoch)
        if (length(val_hist) > 0)
          msg <- sprintf("%s  val %.6f", msg, val_epoch)
        cat(msg, "\n")}
    }

    # ---- Best-model bookkeeping --------------------------------------
    if (metric < best_val) {
      best_val  <- metric
      best_state <- lapply(model$state_dict(), function(tensor) tensor$clone())
      no_imp    <- 0
    } else {
      no_imp <- no_imp + 1
    }

    # ---- Early-stop decision -----------------------------------------
    if (no_imp >= patience) {
      if (verbose) cat("Early stop.\n")
      break
    }
  }

  if (!is.null(best_state)) model$load_state_dict(best_state)

  ## ── build history data frame ---------------------------------------
  epoch_vec <- seq_along(train_hist)
  history <- rbind(
    data.frame(epoch = epoch_vec, set = "train", crps = train_hist),
    data.frame(epoch = epoch_vec, set = "validation", crps = val_hist)
  )

  ## ── ggplot ----------------------------------------------------------

  loss_plot <- ggplot(history,
                      ggplot2::aes(x = .data$epoch, y = .data$crps, colour = .data$set)) +
    geom_line(linewidth = 1) +
    geom_point(size = 1.2) +
    scale_colour_manual(values = c("#1B9E77", "#D95F02"),
                        breaks = c("train", "validation"),
                        na.translate = FALSE) +
    labs(x = "Epoch",
         y = "CRPS (ensemble)",
         colour = NULL) +
    theme_light()


  ## ── return ----------------------------------------------------------
  out <- list(model   = model,
              history = history,
              loss_plot = loss_plot)
  out
}

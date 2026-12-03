# Shift the median without changing the spread, and optionally rescale deviations.
affine_forecast <- function(dist, old_center, new_center, scale) {
  force(dist); force(old_center); force(new_center); force(scale)
  if (!is.finite(scale) || scale < 0) stop("invalid forecast scale")
  if (scale == 0) return(empirical_forecast(new_center))
  list(rfun = function(n) new_center + scale * (dist$rfun(n) - old_center),
       dfun = function(x) dist$dfun(old_center + (x - new_center) / scale) / scale,
       pfun = function(x) dist$pfun(old_center + (x - new_center) / scale),
       qfun = function(p) new_center + scale * (dist$qfun(p) - old_center))
}

recent_volatility_factor <- function(ts, window) {
  if (length(ts) < window + 1L) stop("volatility_window needs at least window + 1 observations")
  if (any(head(ts, -1L) == 0)) stop("volatility scaling requires nonzero lagged observations")
  returns <- diff(ts) / head(ts, -1L)
  if (any(!is.finite(returns))) stop("volatility scaling requires finite returns")
  reference <- stats::sd(returns)
  if (!is.finite(reference) || reference <= 1e-12) return(1)
  max(.5, min(2, stats::sd(tail(returns, window)) / reference))
}

validate_calibration_history <- function(history, origin, alpha, window, min_calibration) {
  required <- c("origin", "horizon", "actual", "median", "lower", "upper")
  if (!is.data.frame(history) || !all(required %in% names(history)) ||
      !all(vapply(history[required], is.numeric, logical(1))) ||
      any(!vapply(history[required], function(x) all(is.finite(x)), logical(1))) ||
      anyDuplicated(history[c("origin", "horizon")]) ||
      any(history$origin < 1 | history$origin != floor(history$origin) |
          history$horizon < 1 | history$horizon != floor(history$horizon)) ||
      any(history$lower > history$median | history$median > history$upper))
    stop("invalid or duplicate calibration_history rows")
  if ("model" %in% names(history) && (anyNA(history$model) || length(unique(history$model)) > 1L))
    stop("calibration_history must contain forecasts from one model")
  if (!is.numeric(origin) || length(origin) != 1L || !is.finite(origin) || origin < 1 || origin != floor(origin))
    stop("calibration_origin must be the positive integer index of the latest observation")
  if (!is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha) || alpha <= 0 || alpha >= .5)
    stop("alpha must be between 0 and 0.5")
  if (!is.numeric(window) || length(window) != 1L || !is.finite(window) || window < 1 || window != floor(window) ||
      !is.numeric(min_calibration) || length(min_calibration) != 1L || !is.finite(min_calibration) ||
      min_calibration < 1 || min_calibration != floor(min_calibration) || min_calibration > window)
    stop("calibration_window and calibration_min must be positive integers, with calibration_min <= calibration_window")
  invisible(TRUE)
}

calibration_for_forecast <- function(history, origin, horizon, dist, alpha, window, min_calibration) {
  keep <- history$horizon == horizon & history$origin + history$horizon <= origin
  prior <- history[keep, c("origin", "horizon", "actual", "median", "lower", "upper"), drop = FALSE]
  q <- dist$qfun(c(alpha, .5, 1 - alpha))
  current <- data.frame(origin = origin, horizon = horizon, actual = q[2], median = q[2], lower = q[1], upper = q[3])
  all <- rbind(prior, current)
  all$model <- "forecast"
  result <- calibrate_intervals(all, alpha, window, min_calibration)
  last <- result[nrow(result), ]
  list(n = last$calibration_n, multiplier = last$calibration_multiplier)
}

#' Select forecast-median shrinkage from matured rolling forecasts
#'
#' Selects the candidate weight minimizing mean absolute error or mean absolute
#' percentage error on earlier forecasts for the requested horizon. Only rows
#' whose target index is no later than \code{as_of} are used. Obtain forecasts
#' from an unshrunk model with \code{rolling_evaluate()}. Results are a tuning
#' step and must be assessed on later, independent forecast origins.
#' @param forecasts Data frame with origin, horizon, anchor, actual and median;
#'   it may also contain a model column from \code{rolling_evaluate()}.
#' @param as_of Integer index of the latest observation available for tuning.
#' @param horizon Positive integer horizon to tune.
#' @param model Model name when the forecast table contains multiple models.
#' @param candidates Numeric candidate shrinkage weights in [0, 1].
#' @param min_history Minimum number of matured forecasts required.
#' @param metric Either \code{"mae"} or \code{"mape"}; MAPE requires nonzero actuals.
#' @return List with selected \code{weight}, number of observations \code{n},
#'   and a data frame of candidate \code{losses}.
#' @noRd
select_shrinkage <- function(forecasts, as_of, horizon, model = NULL,
                             candidates = seq(0, 1, .25), min_history = 5L,
                             metric = c("mae", "mape")) {
  required <- c("origin", "horizon", "anchor", "actual", "median")
  if (!is.data.frame(forecasts) || !all(required %in% names(forecasts)) ||
      !all(vapply(forecasts[required], is.numeric, logical(1))) ||
      any(!vapply(forecasts[required], function(x) all(is.finite(x)), logical(1))) ||
      any(forecasts$origin < 1 | forecasts$origin != floor(forecasts$origin) |
          forecasts$horizon < 1 | forecasts$horizon != floor(forecasts$horizon)))
    stop("forecasts must contain finite origin, horizon, anchor, actual and median values")
  if (!is.numeric(as_of) || length(as_of) != 1L || !is.finite(as_of) || as_of < 1 || as_of != floor(as_of) ||
      !is.numeric(horizon) || length(horizon) != 1L || !is.finite(horizon) || horizon < 1 || horizon != floor(horizon))
    stop("as_of and horizon must be positive integers")
  if (!is.numeric(candidates) || !length(candidates) || any(!is.finite(candidates)) ||
      any(candidates < 0 | candidates > 1) || anyDuplicated(candidates)) stop("candidates must be unique weights between 0 and 1")
  if (!is.numeric(min_history) || length(min_history) != 1L || !is.finite(min_history) ||
      min_history < 1 || min_history != floor(min_history)) stop("min_history must be a positive integer")
  metric <- match.arg(metric)
  if ("model" %in% names(forecasts)) {
    if (anyNA(forecasts$model)) stop("model names cannot be missing")
    if (is.null(model) && length(unique(forecasts$model)) > 1L) stop("specify a single model")
    if (!is.null(model)) {
      if (length(model) != 1L || is.na(model) || !model %in% forecasts$model) stop("model not found")
      forecasts <- forecasts[forecasts$model == model, , drop = FALSE]
    }
  } else if (!is.null(model)) stop("model requires a model column")
  if (anyDuplicated(forecasts[c("origin", "horizon")])) stop("duplicate forecast rows")
  eligible <- forecasts[forecasts$horizon == horizon & forecasts$origin + forecasts$horizon <= as_of, , drop = FALSE]
  if (nrow(eligible) < min_history) stop("not enough matured forecasts for shrinkage selection")
  if (metric == "mape" && any(eligible$actual == 0)) stop("mape requires nonzero actual values")
  loss <- vapply(candidates, function(w) {
    errors <- abs(eligible$anchor + w * (eligible$median - eligible$anchor) - eligible$actual)
    mean(if (metric == "mape") errors / abs(eligible$actual) else errors)
  }, numeric(1))
  list(weight = candidates[which.min(loss)], n = nrow(eligible),
       losses = data.frame(weight = candidates, loss = loss))
}

#' Fit separate models for selected forecast horizons
#'
#' Calls \code{temper()} once per horizon with \code{future} set to that horizon.
#' The last entry of each fit's \code{pred_funs} is the forecast at that horizon.
#' Each fit requires sufficient history for its own training and chronological
#' validation split; in particular, long horizons require longer input series.
#' @param ts Numeric time series in levels.
#' @param horizons Unique positive integer forecast horizons.
#' @param options_by_horizon Optional named list of argument lists, named like
#'   \code{h5} and \code{h20}. Each overrides shared arguments for that fit,
#'   for example to use different validated shrinkage weights or histories.
#' @param ... Other arguments passed to \code{temper()}, including \code{past}
#'   and \code{latent_dim}. Do not supply \code{future} here.
#' @return Named list of independent \code{temper()} fits, named \code{h5}, etc.
#' @noRd
temper_horizons <- function(ts, horizons, ..., options_by_horizon = NULL) {
  if (!is.numeric(horizons) || !length(horizons) || any(!is.finite(horizons)) ||
      any(horizons < 1 | horizons != floor(horizons)) || anyDuplicated(horizons))
    stop("horizons must be unique positive integers")
  options <- list(...)
  if ("future" %in% names(options) || "ts" %in% names(options)) stop("do not supply future or ts in ...")
  if (!is.null(options_by_horizon)) {
    if (length(options) && (is.null(names(options)) || anyNA(names(options)) ||
                            any(!nzchar(names(options))) || anyDuplicated(names(options))))
      stop("shared options must be uniquely named when using options_by_horizon")
    nms <- names(options_by_horizon)
    if (!is.list(options_by_horizon) || is.null(nms) || anyNA(nms) || any(!nzchar(nms)) ||
        anyDuplicated(nms) || any(!nms %in% paste0("h", horizons))) stop("options_by_horizon must be a named list for the requested horizons")
    for (opts in options_by_horizon) {
      if (!is.list(opts) || (length(opts) && (is.null(names(opts)) || anyNA(names(opts)) ||
          any(!nzchar(names(opts))) || anyDuplicated(names(opts)))) || any(names(opts) %in% c("ts", "future")))
        stop("each horizon option must be a named argument list without ts or future")
    }
  }
  fits <- lapply(horizons, function(h) {
    specific <- options_by_horizon[[paste0("h", h)]]
    fit_options <- if (is.null(specific)) options else utils::modifyList(options, specific, keep.null = TRUE)
    do.call(temper, c(list(ts = ts, future = h), fit_options))
  })
  names(fits) <- paste0("h", horizons)
  fits
}

#' Combine empirical TEMPER forecast distributions
#'
#' Forms a weighted mixture of the empirical marginal distributions from
#' independently fitted models. Each model contributes its assigned weight,
#' regardless of the number of trees in that model. Fits must refer to the same
#' series, origin, horizon and outcome scale. Matching last observations is
#' checked, but callers must ensure the full time-series histories are aligned.
#' This combination pools distributions; it does not average forecast medians
#' or define a joint distribution across horizons.
#' @param fits List of at least two \code{temper()} results fitted with
#'   \code{distribution = "empirical"} and \code{diagnostics = TRUE}.
#' @param weights Optional non-negative model weights; NULL uses equal weights.
#' @return List containing \code{pred_funs}, one weighted empirical forecast
#'   distribution per horizon, and the normalized model \code{weights}. The
#'   result can be used as a model output by \code{rolling_evaluate()}.
#' @noRd
combine_temper <- function(fits, weights = NULL) {
  if (!is.list(fits) || length(fits) < 2L) stop("fits must contain at least two TEMPER fits")
  info <- lapply(fits, function(x) attr(x, "diagnostics"))
  if (any(vapply(info, is.null, logical(1))) ||
      any(!vapply(info, function(x) identical(x$distribution, "empirical") &&
                    is.matrix(x$projected_paths) && is.numeric(x$projected_paths) &&
                    nrow(x$projected_paths) > 0L && ncol(x$projected_paths) > 0L &&
                    all(is.finite(x$projected_paths)) && is.numeric(x$last_observation) &&
                    length(x$last_observation) == 1L && is.finite(x$last_observation), logical(1))))
    stop("each fit must have empirical distribution and valid diagnostics")
  horizons <- vapply(info, function(x) ncol(x$projected_paths), integer(1))
  anchors <- vapply(info, function(x) x$last_observation, numeric(1))
  if (length(unique(horizons)) != 1L || length(unique(anchors)) != 1L)
    stop("fits must have the same forecast horizon and last observation")
  if (is.null(weights)) weights <- rep(1, length(fits))
  if (!is.numeric(weights) || length(weights) != length(fits) ||
      any(!is.finite(weights)) || any(weights < 0) || !is.finite(sum(weights)) || sum(weights) <= 0)
    stop("weights must be finite, non-negative and have positive sum")
  weights <- weights / sum(weights)
  pred_funs <- lapply(seq_len(horizons[1]), function(h) {
    values <- unlist(lapply(info, function(x) x$projected_paths[, h]), use.names = FALSE)
    prob <- unlist(Map(function(x, weight) rep(weight / nrow(x$projected_paths), nrow(x$projected_paths)), info, weights), use.names = FALSE)
    weighted_empirical_forecast(values, prob)
  })
  names(pred_funs) <- paste0("t", seq_len(horizons[1]))
  list(pred_funs = pred_funs, weights = weights)
}

weighted_empirical_forecast <- function(values, weights) {
  keep <- weights > 0
  values <- values[keep]; weights <- weights[keep] / sum(weights[keep])
  ord <- order(values); sorted <- values[ord]; cumulative <- cumsum(weights[ord]); cumulative[length(cumulative)] <- 1
  list(rfun = function(n) values[sample.int(length(values), n, replace = TRUE, prob = weights)],
       dfun = function(x) rep(NA_real_, length(x)),
       pfun = function(x) vapply(x, function(y) if (is.na(y)) NA_real_ else sum(weights[values <= y]), numeric(1)),
       qfun = function(p) {
         if (anyNA(p) || any(p < 0 | p > 1)) stop("probabilities must lie between 0 and 1")
         vapply(p, function(q) sorted[if (q == 0) 1L else which(cumulative + 4 * .Machine$double.eps >= q)[1L]], numeric(1))
       })
}

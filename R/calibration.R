#' Calibrate rolling forecast intervals using previous outcomes
#'
#' Adjusts intervals from \code{rolling_evaluate()$forecasts} by horizon and
#' model using earlier forecast errors. At each origin, only rows whose target
#' time has already been observed are eligible. The calibration score is the
#' absolute error divided by the original interval half-width on the observed
#' side. The chosen empirical quantile rescales both sides of the new interval.
#' Coverage is empirical and is not guaranteed under time dependence or drift.
#'
#' @param forecasts Forecast data frame from \code{rolling_evaluate()}.
#' @param alpha Tail probability on each side of the original interval; it must
#'   match the alpha used when producing forecasts. Target coverage is 1-2*alpha.
#' @param window Maximum number of most recent eligible forecasts per horizon.
#' @param min_calibration Minimum number of eligible forecasts; when there are
#'   too few, the original interval is retained and marked uncalibrated.
#' @return The original rows with calibrated bounds, coverage, width, multiplier
#'   and calibration count appended. Marginal forecast distributions and CRPS
#'   are not changed by this interval-only adjustment.
#' @noRd
calibrate_intervals <- function(forecasts, alpha = 0.1, window = 100L,
                                min_calibration = 20L) {
  required <- c("model", "origin", "horizon", "actual", "median", "lower", "upper")
  if (!is.data.frame(forecasts) || !all(required %in% names(forecasts)) || !nrow(forecasts))
    stop("forecasts must contain the columns produced by rolling_evaluate")
  if (!is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha) || alpha <= 0 || alpha >= 0.5)
    stop("alpha must be between 0 and 0.5")
  if (length(window) != 1L || !is.finite(window) || window < 1 || window != floor(window) ||
      length(min_calibration) != 1L || !is.finite(min_calibration) || min_calibration < 1 ||
      min_calibration != floor(min_calibration) || min_calibration > window)
    stop("window and min_calibration must be positive integers, with min_calibration <= window")
  numeric_cols <- c("origin", "horizon", "actual", "median", "lower", "upper")
  if (!all(vapply(forecasts[numeric_cols], is.numeric, logical(1))) ||
      any(!vapply(forecasts[numeric_cols], function(x) all(is.finite(x)), logical(1))) ||
      any(forecasts$origin < 1 | forecasts$horizon < 1 | forecasts$origin != floor(forecasts$origin) |
          forecasts$horizon != floor(forecasts$horizon)) ||
      any(forecasts$lower > forecasts$median | forecasts$median > forecasts$upper) ||
      anyNA(forecasts$model) || anyDuplicated(forecasts[c("model", "origin", "horizon")]))
    stop("invalid or duplicate forecast rows")
  forecasts$calibration_n <- 0L
  forecasts$calibration_multiplier <- NA_real_
  forecasts$calibrated_lower <- forecasts$lower
  forecasts$calibrated_upper <- forecasts$upper
  for (i in seq_len(nrow(forecasts))) {
    current <- forecasts[i, ]
    eligible <- which(forecasts$model == current$model & forecasts$horizon == current$horizon &
                        forecasts$origin + forecasts$horizon <= current$origin)
    eligible <- tail(eligible[order(forecasts$origin[eligible])], window)
    n <- length(eligible)
    forecasts$calibration_n[i] <- n
    rank <- ceiling((n + 1) * (1 - 2 * alpha))
    if (n < min_calibration || rank > n) next
    history <- forecasts[eligible, ]
    side <- ifelse(history$actual < history$median,
                   history$median - history$lower, history$upper - history$median)
    # Zero-width forecasts cannot supply a stable scale; leave interval unchanged.
    if (any(side <= 0) || current$median <= current$lower || current$upper <= current$median) next
    scores <- abs(history$actual - history$median) / side
    multiplier <- sort(scores)[rank]
    forecasts$calibration_multiplier[i] <- multiplier
    forecasts$calibrated_lower[i] <- current$median - multiplier * (current$median - current$lower)
    forecasts$calibrated_upper[i] <- current$median + multiplier * (current$upper - current$median)
  }
  forecasts$calibrated_width <- forecasts$calibrated_upper - forecasts$calibrated_lower
  forecasts$calibrated_covered <- forecasts$actual >= forecasts$calibrated_lower &
    forecasts$actual <= forecasts$calibrated_upper
  forecasts
}


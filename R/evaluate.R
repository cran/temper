#' Evaluate probabilistic forecasts at rolling origins
#'
#' Fits each supplied forecast function using only observations through each
#' origin. It scores the returned marginal distributions on the original series
#' scale, separately by horizon. The CRPS is a Monte Carlo estimate based on
#' draws from each final predictive distribution.
#'
#' @param ts Numeric vector without missing or non-finite observations.
#' @param origins Integer indices of the last available observation at each origin.
#' @param future Positive integer forecast horizon.
#' @param models Named list of functions. Each receives \code{(ts, future)} and
#'   returns a list containing \code{pred_funs}, a horizon-length list whose
#'   entries provide \code{qfun} and \code{rfun}, as returned by \code{temper()}.
#'   Wrap temper and other models in functions to supply their options.
#' @param alpha Tail probability on each side of the prediction interval. The
#'   nominal coverage is \code{1 - 2 * alpha}.
#' @param draws Number of Monte Carlo draws per forecast, at least two.
#' @param seed Integer seed for scoring. Forecast functions control their own seeds.
#' @return A list with \code{forecasts}, containing per-origin and horizon scores,
#'   and \code{summary}, containing MAE, RMSE, mean CRPS, interval coverage and
#'   interval width by model and horizon.
#' @return A list with \code{forecasts} (one row per origin, model and
#'   horizon) and \code{summary} (metrics aggregated by model and horizon).
#'   The point forecast is the predictive median. Coverage is the observed
#'   fraction within the specified interval.
#' @examples
#' naive <- function(ts, future) {
#'   value <- tail(ts, 1)
#'   list(pred_funs = replicate(future, list(
#'     qfun = function(p) rep(value, length(p)),
#'     rfun = function(n) rep(value, n)), simplify = FALSE))
#' }
#' rolling_evaluate(1:20, origins = c(10, 15), future = 2,
#'                  models = list(naive = naive), draws = 50)$summary
#' @noRd
rolling_evaluate <- function(ts, origins, future, models, alpha = 0.1,
                             draws = 1000L, seed = 42L) {
  if (!is.numeric(ts) || !is.null(dim(ts)) || any(!is.finite(ts)))
    stop("ts must be a finite numeric vector")
  if (length(future) != 1L || !is.finite(future) || future < 1 || future != floor(future))
    stop("future must be a positive integer")
  if (!is.numeric(origins) || !length(origins) || any(!is.finite(origins)) ||
      any(origins != floor(origins)) || any(origins < 1 | origins + future > length(ts)) ||
      anyDuplicated(origins)) stop("origins must be unique valid integer indices with future observations")
  if (!is.list(models) || !length(models) || is.null(names(models)) ||
      anyNA(names(models)) || any(!nzchar(names(models))) || anyDuplicated(names(models)) ||
      !all(vapply(models, is.function, logical(1)))) stop("models must be a uniquely named list of functions")
  if (length(alpha) != 1L || !is.finite(alpha) || alpha <= 0 || alpha >= 0.5)
    stop("alpha must be between 0 and 0.5")
  if (length(draws) != 1L || !is.finite(draws) || draws < 2 || draws != floor(draws))
    stop("draws must be an integer of at least two")
  rows <- list()
  for (origin in origins) for (name in names(models)) {
    fit <- models[[name]](ts[seq_len(origin)], future)
    if (!is.list(fit$pred_funs) || length(fit$pred_funs) != future)
      stop("model ", name, " must return one pred_funs entry per horizon")
    for (h in seq_len(future)) {
      dist <- fit$pred_funs[[h]]
      if (!is.function(dist$qfun) || !is.function(dist$rfun))
        stop("each pred_funs entry must provide qfun and rfun functions")
      q <- dist$qfun(c(alpha, 0.5, 1 - alpha))
      # Fixed evaluation seed, independent of random numbers used during fitting.
      set.seed(seed + match(origin, origins) * length(models) * future +
                 (match(name, names(models)) - 1L) * future + h)
      sample <- dist$rfun(draws)
      if (length(q) != 3L || any(!is.finite(q)) || any(diff(q) < 0) ||
          length(sample) != draws || any(!is.finite(sample)))
        stop("model ", name, " returned invalid quantiles or draws")
      actual <- ts[origin + h]
      ordered <- sort(sample)
      # Half of the mean pairwise absolute difference, including diagonal terms.
      spread <- sum((2 * seq_len(draws) - draws - 1) * ordered) / draws^2
      rows[[length(rows) + 1L]] <- data.frame(model = name, origin = origin, anchor = ts[origin],
        horizon = h, actual = actual, median = q[2], lower = q[1], upper = q[3],
        error = q[2] - actual, crps = mean(abs(sample - actual)) - spread,
        covered = actual >= q[1] && actual <= q[3], width = q[3] - q[1])
    }
  }
  forecasts <- do.call(rbind, rows)
  groups <- split(forecasts, list(forecasts$model, forecasts$horizon), drop = TRUE)
  summary <- do.call(rbind, lapply(groups, function(z) data.frame(
    model = z$model[1], horizon = z$horizon[1], n = nrow(z),
    mae = mean(abs(z$error)), rmse = sqrt(mean(z$error^2)), crps = mean(z$crps),
    coverage = mean(z$covered), interval_width = mean(z$width))))
  rownames(summary) <- NULL
  list(forecasts = forecasts, summary = summary)
}

